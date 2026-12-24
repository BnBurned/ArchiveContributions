"""Learned feature scorer of the paper's baselines (phase 4 D): a small logistic model that
re-orders the top-N candidate pool instead of a cross-encoder. numpy only. Use it with a BM25
store (evals/bm25.py), which the features were trained on.

Features are cheap quantities Limbo already has (or can compute in well under a millisecond
per node): scores, ranks, text overlap. The model is a JSON file: feature names, mean/std
for standardisation, weights, bias. Training: scripts/vb3_ltr_train.py.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from archive.casefold import tokens
from archive.contracts import LimboConfig
from archive.limbo import Limbo, qexpand
from archive.rerank import reorder

FEATURES = (
    "sim",        # max weighted cosine to the queries
    "sim_rank",   # 1 / (1 + rank by sim inside the pool)
    "bm25",       # BM25 score / best BM25 score of the search (0 if not retrieved)
    "bm25_rank",  # 1 / (1 + BM25 rank), 0 if not retrieved
    "act",        # spreading activation (seed score / graph)
    "hops",       # graph distance from the nearest seed (capped at 3)
    "rank",       # 1 / (1 + original rank in the pool)
    "scored",     # 1 if it was a scored candidate, 0 if backfill
    "loglen",     # log(1 + words in the node text)
    "cover",      # share of the query's content terms found in label + text
    "speaker",    # +1 the speaker the query names, -1 another speaker, 0 none/ambiguous
    "adjacent",   # 1 if a graph neighbour is among the 5 best candidates
)
TOP_NEIGHBOUR = 5


def load_model(path: str) -> dict:
    return _load(path, Path(path).stat().st_mtime_ns)  # cache key includes mtime: retraining takes effect


@lru_cache(maxsize=8)
def _load(path: str, _mtime: int) -> dict:
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    for k in ("features", "mean", "std", "w", "b"):
        if k not in m:
            raise ValueError(f"ltr model {path} lacks {k!r}")
    unknown = [f for f in m["features"] if f not in FEATURES]
    if unknown:
        raise ValueError(f"ltr model {path}: unknown features {unknown}")
    return m


def logits(model: dict, x: np.ndarray) -> np.ndarray:
    """x: (n, len(FEATURES)) in FEATURES order; the model picks and standardises its own."""
    cols = [FEATURES.index(f) for f in model["features"]]
    z = (x[:, cols] - np.asarray(model["mean"])) / np.maximum(np.asarray(model["std"]), 1e-9)
    return z @ np.asarray(model["w"]) + float(model["b"])


def featurize(limbo, stm, sc, pool: list[str]) -> np.ndarray:
    """(len(pool), len(FEATURES)) feature matrix. `pool` is in the old (original) order."""
    store = limbo.store
    n = len(pool)
    x = np.zeros((n, len(FEATURES)), dtype=np.float64)
    f = {name: i for i, name in enumerate(FEATURES)}
    queries = limbo._queries(stm)
    qv = limbo._query_vectors([q[1] for q in queries])
    qw = np.array([q[2] for q in queries], dtype=np.float32)
    sim = np.zeros(n)
    for i, nid in enumerate(pool):
        if nid in sc.sim:
            sim[i] = sc.sim[nid]
        else:
            v = store.get_vector(nid)
            sim[i] = 0.0 if v is None else float(np.max(qw * np.maximum(0.0, qv @ v)))
    sim_rank = np.empty(n)
    sim_rank[np.argsort(-sim, kind="stable")] = 1.0 / (1.0 + np.arange(n))
    focus = stm.focused()
    text = queries[0][1] + (f" {focus.text}" if focus is not None else "")
    hits = store.text_search(text, 2 * n, kinds=None)
    top = hits[0].score if hits and hits[0].score > 0 else 0.0
    bm = {h.id: (h.score / top if top else 0.0, 1.0 / (1.0 + r)) for r, h in enumerate(hits)}
    terms = set(qexpand.content(queries[0][1]))
    nodes = {nd.id: nd for nd in store.get_nodes(pool)}
    names = limbo._speakers()
    target = limbo._target_speaker(stm) if names else None
    best = set(pool[:TOP_NEIGHBOUR])
    for i, nid in enumerate(pool):
        x[i, f["sim"]] = sim[i]
        x[i, f["sim_rank"]] = sim_rank[i]
        b, br = bm.get(nid, (0.0, 0.0))
        x[i, f["bm25"]], x[i, f["bm25_rank"]] = b, br
        x[i, f["act"]] = sc.act.get(nid, 0.0)
        x[i, f["hops"]] = min(3, sc.hops.get(nid, 0))
        x[i, f["rank"]] = 1.0 / (1.0 + i)
        x[i, f["scored"]] = 1.0 if nid in sc.act else 0.0
        nd = nodes.get(nid)
        if nd is not None:
            words = nd.text.split()
            x[i, f["loglen"]] = math.log1p(len(words))
            if terms:
                have = set(tokens(f"{nd.label} {nd.text}"))
                x[i, f["cover"]] = len(terms & have) / len(terms)
        who = limbo._spk.get(nid)
        if target is not None and who is not None:
            x[i, f["speaker"]] = 1.0 if who == target else -1.0
        if nid not in best:
            for e in store.edges_of(nid, "both"):
                if (e.dst if e.src == nid else e.src) in best:
                    x[i, f["adjacent"]] = 1.0
                    break
    return x


@dataclass(frozen=True, slots=True)
class LtrConfig(LimboConfig):
    """The first ltr_pool unpinned candidates are re-ordered by the model in the JSON file
    ltr_model. ltr_mode: "pure" sorts by the learned score, "rrf" fuses it with the old rank,
    "log" only records the features (training)."""

    ltr_pool: int = 0
    ltr_mode: str = "pure"
    ltr_model: str = ""


class LtrLimbo(Limbo):
    last_pool: tuple[list[str], np.ndarray] | None = None  # training hook: last pool and features

    def _rescore(self, stm, order: list[str], pins: set[str]) -> list[str]:
        c = self.config
        if getattr(c, "ltr_pool", 0) <= 0:
            return order
        rest = [n for n in order if n not in pins]
        pool, tail = rest[: c.ltr_pool], rest[c.ltr_pool :]
        if len(pool) < 2:
            return order
        x = featurize(self, stm, self._last_sc, pool)
        self.last_pool = (pool, x)
        if c.ltr_mode == "log":
            return order
        z = logits(load_model(c.ltr_model), x)
        new = reorder(pool, [float(v) for v in z], c.ltr_mode)
        return [n for n in order if n in pins] + new + tail
