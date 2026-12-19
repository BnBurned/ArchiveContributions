"""Limbo as an eval condition, plus the paper's ablations (evals/README.md §2).

`limbo` runs the real system: ShortTermMemory + Limbo.preload at task start
(Limbo cleared), Limbo.refocus at each step. Every variant uses the budget the
runner passes (R8), never one of its own.

Ablations:
  limbo_no_graph / no_expand / no_text  LimboConfig switches
  limbo_no_clear     Limbo is never cleared: the new task's candidates compete
                     with the previous load by score, then the union is packed
  limbo_no_refocus   preload at task start only; steps reuse the task-level
                     ranking (repacked only to fit the step's budget)
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

from archive.contracts import Embedder, LimboConfig, LongTermStore, Step, Task, TokenCounter
from archive.limbo import Limbo
from archive.stm import ShortTermMemory
from evals.bench.world import BenchTask, World
from evals.conditions import register
from evals.conditions.base import LoadResult
from evals.conditions.packing import pack

FROZEN_PATH = Path(__file__).resolve().parent.parent / "configs" / "frozen.json"


def frozen_config(key: str = "limbo_config") -> dict:
    """A LimboConfig frozen after dev tuning (evals/configs/frozen.json).

    The v1 and v2 configs were frozen before ADR-0013 made `relations="auto"` and
    ADR-0014 made `ids="short"` the defaults, so they pin the rendering they were
    tuned and tested with ("always", "full"); their published numbers reproduce
    exactly. v3 (built on the v2 config) therefore keeps full ids too."""
    cfg = {}
    if FROZEN_PATH.exists():
        cfg = dict(json.loads(FROZEN_PATH.read_text(encoding="utf-8")).get(key, {}))
    if key in ("limbo_config", "limbo_v2_config"):
        cfg.setdefault("relations", "always")
        cfg.setdefault("ids", "full")  # ADR-0014: frozen before short ids
    return cfg


class LimboCondition:
    def __init__(
        self,
        name: str = "limbo",
        *,
        clear: bool = True,
        refocus: bool = True,
        **config: object,
    ) -> None:
        self.name = name
        self.clear = clear
        self.refocus = refocus
        self.config = LimboConfig(**{**frozen_config(), **config})

    def setup(
        self, world: World, store: LongTermStore, embedder: Embedder, counter: TokenCounter
    ) -> None:
        self.store = store
        self.counter = counter
        self.limbo = Limbo(store, embedder, counter, self.config)
        self.stm = ShortTermMemory()
        self.carry: dict[str, float] = {}  # no_clear: previous load, id -> score
        self.task_rank: list[str] = []  # no_refocus: task-level ranking

    # ranking helpers for the ablations that bypass Limbo's own packer
    def _ranked(self, extra: dict[str, float] | None = None) -> list[str]:
        scores = {
            e.node_id: e.score
            for e in self.limbo.candidates(self.stm)
            if e.score >= self.config.min_score
        }
        for nid, s in (extra or {}).items():
            scores[nid] = max(scores.get(nid, 0.0), s)
        return sorted(scores, key=lambda i: (-scores[i], i))

    def _packed(self, ranked: list[str], budget: int, t0: float) -> LoadResult:
        ids, text = pack(self.store, ranked, budget, self.counter)
        return LoadResult(tuple(ids), self.counter.count(text), _ms(t0), text)

    def load(self, bt: BenchTask, step: Step | None, stm_text: str, budget: int) -> LoadResult:
        t0 = time.perf_counter()
        if step is None:
            task = Task(bt.task.id, bt.task.title, bt.task.instruction, bt.task.refs)
            self.stm.start(task, [replace(s) for s in bt.steps])
            if not self.clear:
                ranked = self._ranked(self.carry)
                res = self._packed(ranked, budget, t0)
                scores = {e.node_id: e.score for e in self.limbo.candidates(self.stm)}
                old = self.carry
                self.carry = {i: max(scores.get(i, 0.0), old.get(i, 0.0)) for i in res.node_ids}
                return res
            if not self.refocus:
                self.task_rank = self._ranked()
                return self._packed(self.task_rank, budget, t0)
            self.limbo.preload(self.stm, budget)
        else:
            self.stm.focus(step.id)
            if not self.clear:
                ranked = self._ranked(self.carry)
                return self._packed(ranked, budget, t0)
            if not self.refocus:
                return self._packed(self.task_rank, budget, t0)
            self.limbo.refocus(self.stm, budget)
        text = self.limbo.render()
        return LoadResult(self.limbo.node_ids, self.counter.count(text), _ms(t0), text)


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


@register("limbo")
def _limbo(**kw):
    return LimboCondition("limbo", **kw)


@register("limbo_no_graph")
def _no_graph(**kw):
    return LimboCondition("limbo_no_graph", use_graph=False, **kw)


@register("limbo_no_expand")
def _no_expand(**kw):
    return LimboCondition("limbo_no_expand", use_expand=False, **kw)


@register("limbo_no_text")
def _no_text(**kw):
    return LimboCondition("limbo_no_text", use_text=False, **kw)


@register("limbo_no_clear")
def _no_clear(**kw):
    return LimboCondition("limbo_no_clear", clear=False, **kw)


@register("limbo_no_refocus")
def _no_refocus(**kw):
    return LimboCondition("limbo_no_refocus", refocus=False, **kw)


@register("limbo_v2")
def _v2(**kw):
    """Post-hoc v2 (ADR-0011): v1 plus budget backfill. Designed after the v1
    test results at 32k+ windows; see docs/RESULTS.md section 6."""
    return LimboCondition("limbo_v2", **{**frozen_config("limbo_v2_config"), **kw})


@register("limbo_v3")
def _v3(**kw):
    """v3 (ADR-0013): frozen v2 with relation lines only if room (`relations="auto"`).
    Designed after the T-114 dev results (render0, which was built on v2)."""
    return LimboCondition(
        "limbo_v3", **{**frozen_config("limbo_v2_config"), "relations": "auto", **kw}
    )


@register("limbo_v1_auto")
def _v1_auto(**kw):
    """Ablation for v3: frozen v1 (no backfill) with relations="auto"."""
    return LimboCondition("limbo_v1_auto", **{**frozen_config(), "relations": "auto", **kw})


@register("limbo_v4")
def _v4(**kw):
    """v4 (ADR-0014): v3 with short node references ("#3") in block headers."""
    cfg = {**frozen_config("limbo_v2_config"), "relations": "auto", "ids": "short"}
    return LimboCondition("limbo_v4", **{**cfg, **kw})


def _v4_gated(floor: float):
    def make_cond(**kw):
        cfg = {**frozen_config("limbo_v2_config"), "relations": "auto", "ids": "short"}
        name = f"limbo_v4_rel{int(floor * 100)}"
        return LimboCondition(name, **{**cfg, "relevance_floor": floor, **kw})

    return make_cond


# T-117 experiment: v4 with "fill until relevance drops" instead of "fill the budget"
for _floor in (0.3, 0.5, 0.7):
    register(f"limbo_v4_rel{int(_floor * 100)}")(_v4_gated(_floor))


def _mmr(lam: float):
    def make_cond(**kw):
        cfg = {**frozen_config("limbo_v2_config"), "relations": "auto", "ids": "short"}
        return LimboCondition(f"limbo_mmr{int(lam * 100)}", **{**cfg, "mmr_lambda": lam, **kw})

    return make_cond


# T-117 research: v5 + maximal marginal relevance ordering before packing.
for _lam in (0.1, 0.2, 0.4):
    register(f"limbo_mmr{int(_lam * 100)}")(_mmr(_lam))


@register("limbo_v4_no_expand")
def _v4_no_expand(**kw):
    """Change C: limbo_v4 with embedding expansion switched off (use_expand=False)."""
    cfg = {**frozen_config("limbo_v2_config"), "relations": "auto", "ids": "short"}
    return LimboCondition("limbo_v4_no_expand", **{**cfg, "use_expand": False, **kw})
