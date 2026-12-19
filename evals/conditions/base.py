"""Condition protocol: one way of filling the context's memory slot.

The runner, for each world and window size:
  1. builds a fresh store holding the world (nodes, edges, episodes, vectors),
  2. calls condition.setup(world, store, embedder, counter) once,
  3. walks the tasks in order; for each task calls load(bt, None, stm, budget)
     at task start, then load(bt, step, stm, budget) for each step in order,
  4. scores each LoadResult against the gold sets.

`budget_tokens` is identical for every condition at the same point: it is
archive.context.budget.compute_budget(profile, tokens(stm_text)).limbo_tokens.
A condition must never return more than `budget_tokens` tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from archive.contracts import Embedder, LongTermStore, Step, TokenCounter
from evals.bench.world import BenchTask, World


@dataclass(frozen=True)
class LoadResult:
    node_ids: tuple[str, ...]  # nodes whose content is in the memory slot
    tokens: int  # tokens of `text`, counted with the runner's counter
    elapsed_ms: float
    text: str = ""


class Condition(Protocol):
    name: str

    def setup(
        self, world: World, store: LongTermStore, embedder: Embedder, counter: TokenCounter
    ) -> None: ...

    def load(
        self, bt: BenchTask, step: Step | None, stm_text: str, budget_tokens: int
    ) -> LoadResult: ...
