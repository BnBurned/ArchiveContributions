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
import sqlite3
import time

import numpy as np

RERANK_MODES = ("pure", "rrf")


class CrossEncoder:
    def __init__(self, model_path: str, tokenizer_path: str, max_len: int = 256,
                 batch: int = 32, cache_path: str | None = None, threads: int = 4) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self._sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self._tok = Tokenizer.from_file(tokenizer_path)
        self._tok.enable_truncation(max_length=max_len, strategy="longest_first")
        self._tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tag = f"{hashlib.sha1(model_path.encode()).hexdigest()[:8]}:{max_len}"
        self.batch = batch
        self.infer_ms = 0.0  # time spent in model calls (cache misses only)
        self.infer_pairs = 0
        self._memo: dict[tuple[str, str], float] = {}
        self._db = None
        if cache_path:
            self._db = sqlite3.connect(cache_path)
            self._db.execute("CREATE TABLE IF NOT EXISTS ce (k TEXT PRIMARY KEY, s REAL)")

    def _key(self, q: str, p: str) -> str:
        return hashlib.sha1(f"{self.tag}\x00{q}\x00{p}".encode()).hexdigest()

    def _run(self, q: str, ps: list[str]) -> list[float]:
        out: list[float] = []
        t0 = time.perf_counter()
        for i in range(0, len(ps), self.batch):
            enc = self._tok.encode_batch([(q, p) for p in ps[i : i + self.batch]])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            feed = {"input_ids": ids,
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
                    "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64)}
            out.extend(float(x) for x in self._sess.run(None, feed)[0][:, 0])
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
