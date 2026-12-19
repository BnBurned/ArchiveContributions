"""STM text for a benchmark load point, rendered by the real ShortTermMemory so
budgets match the live system exactly. Steps before the current one are done."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

from archive.contracts import Step, StepStatus
from archive.stm import ShortTermMemory
from evals.bench.world import BenchTask

_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)


def build_stm(bt: BenchTask, step: Step | None) -> ShortTermMemory:
    stm = ShortTermMemory(clock=lambda: bt.task.created_at or _EPOCH)
    stm.start(bt.task, [replace(s) for s in bt.steps])
    if step is not None:
        for s in bt.steps:
            if s.id == step.id:
                break
            stm.set_status(s.id, StepStatus.DONE)
        stm.focus(step.id)
    return stm


def render_stm(bt: BenchTask, step: Step | None) -> str:
    return build_stm(bt, step).render()
