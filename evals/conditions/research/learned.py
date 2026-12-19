"""T-122: learned Limbo parameters and a small linear candidate re-scorer.

The condition never reads gold. ``fit_scorer.py`` reads gold only in the fitting
and evaluation code, outside any condition. ``r_learned_params`` accepts a fitted
JSON object or path; ``r_learned_rescore`` additionally re-ranks Limbo's pool
with a handful of per-candidate weights. The frozen v5 control shares the same
entry and pool feature extraction so a fair control can be measured.

Backfill-only candidates (score 0, entering only via Limbo._backfill) are
included in the ranking pool with their own features (kNN rank, text rank,
RRF rank, cosine, ``in_scored_pool``). The re-scorer produces one calibrated
score for every candidate in the pool, so scored and backfill nodes compete
on the same scale.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from archive.context.render import node_relations, render_node
from archive.contracts import LimboConfig, LimboEntry, Node, NodeKind, Task
from archive.limbo import Limbo
from archive.limbo.limbo import LOADABLE, MAX_RELATIONS, _Scores
from archive.stm import ShortTermMemory
from evals.conditions import register
from evals.conditions.base import LoadResult
from evals.conditions.limbo import LimboCondition, _ms, frozen_config

# Limbo's query-specific values, source, kind, size, rank, and backfill features.
FEATURE_NAMES = (
    "bias",
    "sim",
    "act",
    "txt",
    "ref",
    "hops",
    "rank_sim",
    "rank_act",
    "rank_txt",
    "rank_total",
    "has_knn",
    "has_text",
    "has_edge",
    "has_near",
    "reason_count",
    "kind_entity",
    "kind_concept",
    "kind_skill",
    "kind_fact",
    "kind_memory",
    "log_text_length",
    "token_count",
    "in_scored_pool",
    "knn_rank",
    "text_rank",
    "rrf_score",
    "cosine_sim",
)
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}
V5 = {
    **frozen_config("limbo_v2_config"),
    "relations": "auto",
    "ids": "short",
}


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    """Gold-free features for one possible load point."""

    suite: str
    world: str
    task: str
    step: str
    window: int
    budget: int
    node_id: str
    tokens: int
    features: tuple[float, ...]
    label: bool = False

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


class LinearRescorer:
    """Fixed-feature linear ranker; JSON weights are its entire model."""

    def __init__(
        self,
        weights: Sequence[float] | Mapping[str, float],
        *,
        center: Sequence[float] | None = None,
        scale: Sequence[float] | None = None,
    ) -> None:
        if isinstance(weights, Mapping):
            unknown = set(weights) - set(FEATURE_NAMES)
            if unknown:
                raise ValueError(f"unknown feature names: {sorted(unknown)}")
            weights = [weights.get(name, 0.0) for name in FEATURE_NAMES]
        self.weights = np.asarray(weights, dtype=np.float64)
        if self.weights.shape != (len(FEATURE_NAMES),):
            raise ValueError(f"need {len(FEATURE_NAMES)} weights")
        self.center = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        self.scale = np.ones(len(FEATURE_NAMES), dtype=np.float64)
        if center is not None:
            self.center = np.asarray(center, dtype=np.float64)
            self.scale = (
                np.ones(len(FEATURE_NAMES), dtype=np.float64)
                if scale is None
                else np.asarray(scale, dtype=np.float64)
            )
            if self.center.shape != self.weights.shape or self.scale.shape != self.weights.shape:
                raise ValueError("center/scale must match weights")
            if np.any(self.scale <= 0):
                raise ValueError("feature scales must be positive")

    def score(self, features: Sequence[float]) -> float:
        x = np.asarray(features, dtype=np.float64)
        if x.shape != self.weights.shape:
            raise ValueError("wrong feature count")
        return float(((x - self.center) / self.scale) @ self.weights)

    def score_matrix(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES):
            raise ValueError("expected rows of fixed candidate features")
        return ((x - self.center) / self.scale) @ self.weights

    def to_json(self) -> dict[str, Any]:
        return {
            "features": list(FEATURE_NAMES),
            "weights": self.weights.tolist(),
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
        }


def _ranks(values: Mapping[str, float], ids: Sequence[str]) -> dict[str, float]:
    order = sorted(ids, key=lambda nid: (-values.get(nid, 0.0), nid))
    n = max(1, len(order) - 1)
    return {nid: 1.0 - i / n for i, nid in enumerate(order)}


def all_rank_features(sc: _Scores, config: LimboConfig) -> dict[str, dict[str, float]]:
    """Compute all four per-candidate rank features once per load point."""
    ids = sorted(sc.act)
    total = {
        i: config.w_sim * sc.sim.get(i, 0.0)
        + config.w_graph * sc.act.get(i, 0.0)
        + config.w_text * sc.txt.get(i, 0.0)
        + float(i in sc.ref)
        for i in ids
    }
    return {
        "sim": _ranks(sc.sim, ids),
        "act": _ranks(sc.act, ids),
        "txt": _ranks(sc.txt, ids),
        "total": _ranks(total, ids),
    }


class BackfillFeatures:
    """Per-load-point kNN / text / RRF features for backfill candidates."""

    def __init__(
        self, store, queries: list[tuple[str, str, float]], qv: np.ndarray, k: int
    ) -> None:
        # kNN ranking
        knn_lists = [store.knn(q, k, kinds=LOADABLE) for q in qv]
        # text ranking
        text = " ".join(q[1] for q in queries)
        text_list = store.text_search(text, k, kinds=LOADABLE)
        # RRF fused ranking
        rrf: dict[str, float] = {}
        for lst in knn_lists:
            for rank, hit in enumerate(lst, 1):
                rrf[hit.id] = rrf.get(hit.id, 0.0) + 1.0 / (60 + rank)
        for rank, hit in enumerate(text_list, 1):
            rrf[hit.id] = rrf.get(hit.id, 0.0) + 1.0 / (60 + rank)
        self.knn_rank: dict[str, float] = {}
        for lst in knn_lists:
            for rank, hit in enumerate(lst, 1):
                self.knn_rank[hit.id] = min(self.knn_rank.get(hit.id, 1e9), rank)
        self.text_rank: dict[str, float] = {hit.id: rank for rank, hit in enumerate(text_list, 1)}
        self.rrf_score: dict[str, float] = rrf
        self.cosine_sim: dict[str, float] = {}
        for lst in knn_lists:
            for hit in lst:
                self.cosine_sim[hit.id] = max(self.cosine_sim.get(hit.id, 0.0), hit.score)


def candidate_features(
    entry: LimboEntry,
    sc: _Scores,
    node: Node,
    config: LimboConfig,
    counter,
    *,
    is_backfill: bool = False,
    rank_maps: dict[str, dict[str, float]] | None = None,
    bf: BackfillFeatures | None = None,
) -> tuple[float, ...]:
    """Features strictly derived from Limbo scoring and public node fields."""
    nid = entry.node_id
    sim = sc.sim.get(nid, 0.0)
    act = sc.act.get(nid, 0.0)
    txt = sc.txt.get(nid, 0.0)
    ref = float(nid in sc.ref)
    reasons = sc.reasons.get(nid, entry.reasons)
    kind = node.kind.value
    if rank_maps is None:
        rank_maps = all_rank_features(sc, config)
    sim_rank = rank_maps["sim"].get(nid, 0.0)
    act_rank = rank_maps["act"].get(nid, 0.0)
    txt_rank = rank_maps["txt"].get(nid, 0.0)
    total_rank = rank_maps["total"].get(nid, 0.0)
    length = len(node.text)
    tokens = counter.count(render_node(node, ()) + "\n")
    in_scored = float(not is_backfill)
    knn_r = (1.0 / (bf.knn_rank.get(nid, 1e9))) if bf else 0.0
    text_r = (1.0 / bf.text_rank[nid]) if bf and nid in bf.text_rank else 0.0
    rrf_s = bf.rrf_score.get(nid, 0.0) if bf else 0.0
    cos_s = bf.cosine_sim.get(nid, 0.0) if bf else 0.0
    values = (
        1.0,
        sim,
        act,
        txt,
        ref,
        float(entry.hops),
        sim_rank,
        act_rank,
        txt_rank,
        total_rank,
        float(any(r.startswith("knn:") for r in reasons)),
        float(any(r == "text" for r in reasons)),
        float(any(r.startswith("edge:") for r in reasons)),
        float(any(r.startswith("near:") for r in reasons)),
        float(len(reasons)),
        float(kind == NodeKind.ENTITY.value),
        float(kind == NodeKind.CONCEPT.value),
        float(kind == NodeKind.SKILL.value),
        float(kind == NodeKind.FACT.value),
        float(kind == NodeKind.MEMORY.value),
        math.log1p(length),
        float(tokens),
        in_scored,
        knn_r,
        text_r,
        rrf_s,
        cos_s,
    )
    assert len(values) == len(FEATURE_NAMES)
    return values


class ResearchLimbo(Limbo):
    """Expose scored pools and backfill without changing Limbo's scoring."""

    def feature_pool(
        self, stm: ShortTermMemory, budget: int
    ) -> tuple[_Scores, list[str], dict[str, Node]]:
        sc = self._score(stm, budget)
        order = sorted(sc.act, key=lambda nid: (-self._total(sc, nid), nid))
        if self.config.backfill_k > 0:
            order += self._backfill(stm, set(order))
        nodes = {nid: self.store.get_node(nid) for nid in order}
        return sc, order, {nid: node for nid, node in nodes.items() if node is not None}


class LearnedCondition(LimboCondition):
    """Gold-free Limbo condition; either parameter-only or with linear re-scoring."""

    def __init__(
        self,
        name: str,
        *,
        params: dict | str | None = None,
        rescore: bool = False,
        **config: object,
    ) -> None:
        cfg = dict(V5)
        model: dict[str, Any] = {}
        if params is not None:
            model = (
                json.loads(Path(params).read_text(encoding="utf-8"))
                if isinstance(params, str)
                else dict(params)
            )
        chosen = model.get("params", model.get("config", model))
        if not isinstance(chosen, dict):
            raise ValueError("fitted params must be a JSON object")
        for key in ("relations", "ids"):
            if key in chosen and chosen[key] != V5[key]:
                raise ValueError(f"T-122 keeps {key}={V5[key]!r}")
        allowed = set(LimboConfig.__dataclass_fields__)
        unknown = set(chosen) - allowed
        if unknown:
            raise ValueError(f"unknown LimboConfig keys: {sorted(unknown)}")
        cfg.update({k: v for k, v in chosen.items() if k not in ("relations", "ids")})
        super().__init__(name, **{**cfg, **config})
        self.rescore = rescore
        fitted = model.get("rescorer", model.get("model"))
        self.model = LinearRescorer(fitted) if fitted is not None else None
        if rescore and self.model is None:
            self.model = LinearRescorer(np.zeros(len(FEATURE_NAMES)))

    def setup(self, world, store, embedder, counter) -> None:
        super().setup(world, store, embedder, counter)
        self.embedder = embedder
        self.limbo = ResearchLimbo(store, embedder, counter, self.config)
        self.world_id = getattr(world, "meta", {}).get("id", str(world.seed))
        self.world_suite = world.suite
        self.feature_ms = 0.0

    def _pack_order(
        self, order: Sequence[str], nodes: Mapping[str, Node], budget: int
    ) -> tuple[list[str], str]:
        """Byte-equivalent v5 packing for an externally supplied order."""
        kept = set(order)
        used = 0
        ids, blocks, by_node = [], {}, {}
        aliases: dict[str, str] = {}
        for nid in order:
            node = nodes.get(nid)
            if node is None:
                continue
            alias = aliases.get(nid) or f"#{len(aliases) + 1}"
            block = render_node(node, (), alias)
            count = self.counter.count(block + "\n")
            if used + count > budget:
                continue
            ids.append(nid)
            blocks[nid] = block
            by_node[nid] = node
            aliases[nid] = alias
            used += count
        if self.config.relations == "auto":
            for nid in ids:
                if used >= budget:
                    break
                rels = node_relations(self.store, nid, MAX_RELATIONS, kept)
                if not rels:
                    continue
                block = render_node(by_node[nid], rels, aliases[nid])
                count = self.counter.count(block + "\n")
                old = self.counter.count(blocks[nid] + "\n")
                if used - old + count <= budget:
                    used += count - old
                    blocks[nid] = block
        return ids, "\n".join(blocks[nid] for nid in ids)

    def load(self, bt, step, stm_text: str, budget: int) -> LoadResult:
        import time

        t0 = time.perf_counter()
        if not self.rescore:
            return super().load(bt, step, stm_text, budget)
        if step is None:
            task = Task(bt.task.id, bt.task.title, bt.task.instruction, bt.task.refs)
            self.stm.start(task, [replace(s) for s in bt.steps])
        else:
            self.stm.focus(step.id)
        sc, order, nodes = self.limbo.feature_pool(self.stm, budget)
        c = self.config
        scored = [
            nid
            for nid in order
            if nid in sc.act
            and c.w_sim * sc.sim.get(nid, 0.0)
            + c.w_graph * sc.act.get(nid, 0.0)
            + c.w_text * sc.txt.get(nid, 0.0)
            + float(nid in sc.ref)
            >= c.min_score
        ]
        backfill = [nid for nid in order if nid not in sc.act]
        # Build backfill features for all candidates in the pool.
        queries = self.limbo._queries(self.stm)
        qv = self.embedder.embed([q[1] for q in queries])
        bf = BackfillFeatures(self.store, queries, qv, c.backfill_k or 200)
        ranks = all_rank_features(sc, c)
        rows = []
        for nid in scored + backfill:
            entry = LimboEntry(nid, 0.0, 0, tuple(sc.reasons.get(nid, ())), sc.hops.get(nid, 0))
            feats = candidate_features(
                entry,
                sc,
                nodes[nid],
                c,
                self.counter,
                is_backfill=nid not in sc.act,
                rank_maps=ranks,
                bf=bf,
            )
            rows.append((self.model.score(feats), nid))
        ranked = [nid for _, nid in sorted(rows, key=lambda row: (-row[0], row[1]))]
        ids, text = self._pack_order(ranked, nodes, budget)
        return LoadResult(tuple(ids), self.counter.count(text), _ms(t0), text)


def _factory(name: str, rescore: bool = False):
    def make(**kw):
        return LearnedCondition(name, rescore=rescore, **kw)

    return make


register("r_learned_params")(_factory("r_learned_params"))
register("r_learned_rescore")(_factory("r_learned_rescore", True))
register("r_learned_control")(_factory("r_learned_control"))
