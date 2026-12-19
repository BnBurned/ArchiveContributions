"""Cross-encoder reranker (onnxruntime + tokenizers, CPU) and pool re-ordering helpers.

CrossEncoder.scores(query, passages) -> list of logits (higher = more relevant) from a
(query, passage) pair model such as ms-marco-MiniLM-L-6-v2. Optional dependencies
(onnxruntime, tokenizers) are imported on first use. Scores are memoised in memory and,
if `cache_path` is given, in a SQLite file keyed by (model, max_len, query, passage).

reorder(ids, scores, mode, cut): `mode` "pure" sorts by score, "rrf" fuses the original
rank with the score rank (reciprocal rank fusion, k=60); `cut` drops items scoring below it.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

import numpy as np

RERANK_MODES = ("pure", "rrf")


def pad_of(tokenizer, tokenizer_path: str | None) -> tuple[int, str]:
    """(pad id, pad token) of a model: the tokenizer's own padding setting, else config.json
    (pad_token_id, next to tokenizer.json), else a pad-looking special token, else BERT's 0/[PAD]."""
    cur = getattr(tokenizer, "padding", None)
    if cur and cur.get("pad_token") is not None and cur.get("pad_id") is not None:
        return int(cur["pad_id"]), str(cur["pad_token"])
    if tokenizer_path:
        cfg = Path(tokenizer_path).with_name("config.json")
        if cfg.is_file():
            pid = json.loads(cfg.read_text(encoding="utf-8")).get("pad_token_id")
            tok = tokenizer.id_to_token(int(pid)) if pid is not None else None
            if tok is not None:
                return int(pid), tok
    for name in ("[PAD]", "<pad>"):
        pid = tokenizer.token_to_id(name)
        if pid is not None:
            return int(pid), name
    return 0, "[PAD]"


class CrossEncoder:
    """`session`/`tokenizer` may be given to use a stand-in (tests); then no file is read.
    The model is fed only the inputs its ONNX session declares (BERT-style models have
    token_type_ids, XLM-R style ones such as bge-reranker do not)."""

    KNOWN_INPUTS = ("input_ids", "attention_mask", "token_type_ids")

    def __init__(self, model_path: str, tokenizer_path: str, max_len: int = 256,
                 batch: int = 32, cache_path: str | None = None, threads: int = 4,
                 *, session=None, tokenizer=None) -> None:
        if session is None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        if tokenizer is None:
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(tokenizer_path)
        self._sess = session
        self._tok = tokenizer
        self._tok.enable_truncation(max_length=max_len, strategy="longest_first")
        pad_id, pad_token = pad_of(self._tok, tokenizer_path)
        self._tok.enable_padding(pad_id=pad_id, pad_token=pad_token)
        self.pad = (pad_id, pad_token)
        declared = [i.name for i in self._sess.get_inputs()]
        unknown = [n for n in declared if n not in self.KNOWN_INPUTS]
        if unknown:
            raise ValueError(f"cross-encoder {model_path}: unsupported model inputs {unknown}; "
                             f"expected some of {list(self.KNOWN_INPUTS)}")
        if "input_ids" not in declared:
            raise ValueError(f"cross-encoder {model_path}: the model declares no input_ids input")
        self.inputs = tuple(declared)
        self.tag = f"{hashlib.sha1(model_path.encode()).hexdigest()[:8]}:{max_len}"
        self.batch = batch
        self.infer_ms = 0.0  # time spent in model calls (cache misses only)
        self.infer_pairs = 0
        self._memo: dict[tuple[str, str], float] = {}
        self._db = None
        if cache_path:
            self._db = sqlite3.connect(cache_path)
            self._db.execute("CREATE TABLE IF NOT EXISTS ce (k TEXT PRIMARY KEY, s REAL)")

    def clear_memo(self) -> None:
        """Forget in-process scores (latency measurements need uncached calls)."""
        self._memo.clear()

    def _key(self, q: str, p: str) -> str:
        return hashlib.sha1(f"{self.tag}\x00{q}\x00{p}".encode()).hexdigest()

    def _run(self, q: str, ps: list[str]) -> list[float]:
        out: list[float] = []
        t0 = time.perf_counter()
        for i in range(0, len(ps), self.batch):
            enc = self._tok.encode_batch([(q, p) for p in ps[i : i + self.batch]])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            cols = {"input_ids": ids,
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
                    "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64)}
            feed = {n: cols[n] for n in self.inputs}
            out.extend(_logits(self._sess.run(None, feed)[0]))
        self.infer_ms += (time.perf_counter() - t0) * 1000.0
        self.infer_pairs += len(ps)
        return out

    def scores(self, query: str, passages: list[str]) -> list[float]:
        res: list[float | None] = [None] * len(passages)
        todo: list[int] = []
        for i, p in enumerate(passages):
            v = self._memo.get((query, p))
            if v is None and self._db is not None:
                row = self._db.execute("SELECT s FROM ce WHERE k=?", (self._key(query, p),)).fetchone()
                v = None if row is None else row[0]
            if v is None:
                todo.append(i)
            else:
                self._memo[(query, p)] = res[i] = v
        if todo:
            new = self._run(query, [passages[i] for i in todo])
            for i, s in zip(todo, new, strict=True):
                res[i] = s
                self._memo[(query, passages[i])] = s
            if self._db is not None:
                self._db.executemany("INSERT OR REPLACE INTO ce VALUES (?, ?)",
                                     [(self._key(query, passages[i]), s) for i, s in zip(todo, new, strict=True)])
                self._db.commit()
        return res  # type: ignore[return-value]


def _logits(raw) -> list[float]:
    """One relevance logit per pair from a model output: (B,) or (B,1) as is; (B,2) as
    log-odds of class 1 over class 0."""
    a = np.asarray(raw, dtype=np.float64)
    if a.ndim == 1:
        return [float(x) for x in a]
    if a.ndim == 2 and a.shape[1] == 1:
        return [float(x) for x in a[:, 0]]
    if a.ndim == 2 and a.shape[1] == 2:
        return [float(x) for x in a[:, 1] - a[:, 0]]
    raise ValueError(f"cross-encoder output of shape {a.shape} is not understood (want (B,), (B,1) or (B,2))")


def reorder(ids: list[str], scores: list[float], mode: str = "pure", cut: float | None = None) -> list[str]:
    """`ids` in their original order with their reranker `scores`; returns the new order."""
    if mode not in RERANK_MODES:
        raise ValueError(f"rerank mode must be one of {RERANK_MODES}, not {mode!r}")
    n = len(ids)
    by_score = sorted(range(n), key=lambda i: (-scores[i], i))
    if mode == "pure":
        order = by_score
    else:
        rank = {i: r for r, i in enumerate(by_score, 1)}
        fused = {i: 1.0 / (60 + i + 1) + 1.0 / (60 + rank[i]) for i in range(n)}
        order = sorted(range(n), key=lambda i: (-fused[i], i))
    if cut is not None:
        order = [i for i in order if scores[i] >= cut]
    return [ids[i] for i in order]
