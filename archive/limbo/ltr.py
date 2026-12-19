"""Learned feature scorer for Limbo (phase 4 D): a small logistic model that re-orders the
top-N candidate pool instead of a cross-encoder. No network, no model download, numpy only.

Features are cheap quantities Limbo already has (or can compute in well under a millisecond
per node): scores, ranks, text overlap. The model is a JSON file: feature names, mean/std
for standardisation, weights, bias. Training lives outside the package (evals scripts).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from archive.casefold import tokens
from archive.limbo import qexpand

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
