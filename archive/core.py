"""MemorySystem: the facade that ties the three tiers together.

    ms = MemorySystem.open("brain.sqlite3", profile="small-8k")   # EmbeddingGemma (ADR-0017)
    ms.remember("pytest", "Python test runner", NodeKind.ENTITY, node_id="pytest")
    ms.start_task("Fix the failing CI", steps=["Reproduce locally", "Patch the test"])
    pack = ms.context()          # STM + Limbo, sized to the model's window
    ms.tools.call("ltm_search", {"query": "flaky test"})

Embedder: `embedder` (default "gemma") writes and searches. Optional two-stage mode,
off by default: `open(..., embedder="model2vec", rerank="gemma")` writes cheap vectors
and lets the reranker re-order Limbo's candidate pool (ADR-0017).

Lifecycle and budget rules: context/ARCHITECTURE.md §5, RULES R4 and R5.
"""

from __future__ import annotations

import uuid
from dataclasses import replace
from collections.abc import Sequence
from typing import Any

from archive.context.assembler import assemble, frame_tokens
from archive.context.budget import PROFILES, compute_budget
from archive.context.tools import LTMTools
from archive.contracts import (
    Clock,
    ContextBudget,
    ContextPack,
    Edge,
    Embedder,
    Episode,
    LimboConfig,
    LongTermStore,
    ModelProfile,
    Node,
    NodeKind,
    PreloadReport,
    Step,
    StepStatus,
    Task,
    TokenCounter,
    utcnow,
)
from archive.embed import DEFAULT_EMBEDDER, get_embedder
from archive.errors import BudgetExceeded, NoActiveTask
from archive.limbo import Limbo
from archive.ltm import InMemoryLTM
from archive.stm import ShortTermMemory
from archive.tokens import DEFAULT_COUNTER

DEFAULT_LIMBO = LimboConfig()


def _new_id(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:12]}"


class MemorySystem:
    def __init__(
        self,
        store: LongTermStore,
        embedder: Embedder,
        profile: ModelProfile,
        *,
        limbo_config: LimboConfig = DEFAULT_LIMBO,
        counter: TokenCounter = DEFAULT_COUNTER,
        clock: Clock = utcnow,
        archive_tasks: bool = True,
        reranker: Embedder | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.profile = profile
        self.counter = counter
        self.archive_tasks = archive_tasks
        self.stm = ShortTermMemory(clock=clock)
        self.limbo = Limbo(store, embedder, counter, limbo_config, reranker=reranker)
        self.tools = LTMTools(store, embedder, counter, limbo=self.limbo, task_id=self._task_id)
        self._budget: ContextBudget | None = None
        self.limbo_cut = 0  # vB4.2: tokens of Limbo's budget that file evidence takes (0 = untouched)
        self.repack_budget: int | None = None  # set: Limbo's budget for the next preload, used as it is
        self.long_task_floor = False  # True: a task too long for the window still gets some evidence

    @classmethod
    def open(
        cls,
        path: str | None = None,
        embedder: str | Embedder = DEFAULT_EMBEDDER,
        profile: str | ModelProfile = "small-8k",
        *,
        limbo_config: LimboConfig = DEFAULT_LIMBO,
        counter: TokenCounter = DEFAULT_COUNTER,
        clock: Clock = utcnow,
        archive_tasks: bool = True,
        rerank: str | Embedder | None = None,
    ) -> MemorySystem:
        emb = get_embedder(embedder) if isinstance(embedder, str) else embedder
        rr = get_embedder(rerank) if isinstance(rerank, str) else rerank
        prof = PROFILES[profile] if isinstance(profile, str) else profile
        if path is None:
            store: LongTermStore = InMemoryLTM(emb.embedder_id, clock)
        else:
            from archive.ltm.sqlite_store import SQLiteLTM

            store = SQLiteLTM(path, emb.embedder_id, clock=clock)
        return cls(
            store,
            emb,
            prof,
            limbo_config=limbo_config,
            counter=counter,
            clock=clock,
            archive_tasks=archive_tasks,
            reranker=rr,
        )

    # ------------------------------------------------------- long-term writes
    def _embed(self, text: str):
        return self.embedder.embed([text])[0]

    def remember(
        self,
        label: str,
        text: str = "",
        kind: NodeKind = NodeKind.CONCEPT,
        *,
        node_id: str | None = None,
        lang: str = "und",
        attrs: dict[str, Any] | None = None,
    ) -> Node:
        node = Node(node_id or _new_id("n"), NodeKind(kind), label, text, lang, attrs or {})
        return self.store.add_node(node, self._embed(node.embed_text()))

    def relate(
        self, src: str, relation: str, dst: str, weight: float = 1.0, *, edge_id: str | None = None
    ) -> Edge:
        return self.store.add_edge(Edge(edge_id or _new_id("e"), src, dst, relation, weight))

    def revise(
        self,
        node_id: str,
        *,
        label: str | None = None,
        text: str | None = None,
        attrs: dict[str, Any] | None = None,
    ) -> Node:
        cur = self.store.get_node(node_id)
        vector = None
        if cur is not None and (label is not None or text is not None):
            probe = Node(cur.id, cur.kind, label or cur.label, cur.text if text is None else text)
            vector = self._embed(probe.embed_text())
        return self.store.update_node(node_id, label=label, text=text, attrs=attrs, vector=vector)

    def log(
        self,
        role: str,
        content: str,
        *,
        mentions: Sequence[str] = (),
        task_id: str | None = None,
    ) -> Episode:
        tid = task_id if task_id is not None else self._task_id()
        ep = Episode(_new_id("p"), role, content, task_id=tid, mentions=tuple(mentions))
        return self.store.add_episode(ep)

    # -------------------------------------------------------- task lifecycle
    def _task_id(self) -> str | None:
        return self.stm.task.id if self.stm.task else None

    def _require_task(self) -> Task:
        if self.stm.task is None:
            raise NoActiveTask("start a task first")
        return self.stm.task

    def _rebudget(self) -> ContextBudget:
        self._budget = compute_budget(self.profile, frame_tokens(self.stm.render(), self.counter))
        if self.limbo_cut:
            self._budget = replace(self._budget, limbo_tokens=max(0, self._budget.limbo_tokens - self.limbo_cut))
        return self._budget

    def _preload(self) -> PreloadReport:
        """Preload Limbo for the current task. With `long_task_floor`, a task so long that nothing
        would load (or that does not fit at all) gets a third of an empty task's share."""
        if self.repack_budget is not None:
            return self.limbo.preload(self.stm, self.repack_budget)
        if not self.long_task_floor:
            return self.limbo.preload(self.stm, self._rebudget().limbo_tokens)
        share = compute_budget(self.profile, 0).limbo_tokens // 3
        floor = max(0, share - self.limbo_cut)
        try:
            budget = self._rebudget().limbo_tokens
        except BudgetExceeded:
            return self.limbo.preload(self.stm, floor)
        report = self.limbo.preload(self.stm, budget)
        if not report.loaded and not self.limbo_cut and budget < floor:  # (files: already an answer)
            report = self.limbo.preload(self.stm, floor)
        return report

    def _archive_current(self) -> None:
        task = self.stm.task
        if task is None or not self.archive_tasks or self.store.get_node(task.id) is not None:
            return
        plan = "; ".join(f"[{s.status}] {s.text}" for s in self.stm.steps)
        text = task.instruction + (f" Plan: {plan}" if plan else "")
        self.remember(task.title, text.strip(), NodeKind.TASK, node_id=task.id)
        for nid in self.limbo.node_ids:
            if self.store.get_node(nid) is not None:
                self.relate(task.id, "used", nid, 0.5)

    def start_task(
        self,
        title: str,
        instruction: str = "",
        *,
        steps: Sequence[str | Step] = (),
        refs: Sequence[str] = (),
        task_id: str | None = None,
    ) -> PreloadReport:
        self._archive_current()
        task = Task(task_id or _new_id("t"), title, instruction, tuple(refs))
        built = [s if isinstance(s, Step) else Step(f"s{i + 1}", s) for i, s in enumerate(steps)]
        self.stm.start(task, built)
        self.limbo.clear()
        return self._preload()

    def add_step(self, text: str, *, refs: Sequence[str] = (), position: int | None = None) -> Step:
        self._require_task()
        return self.stm.add_step(text, refs=refs, position=position)

    def focus(self, step_id: str | None) -> PreloadReport:
        self._require_task()
        self.stm.focus(step_id)
        return self.limbo.refocus(self.stm, self._rebudget().limbo_tokens)

    def complete(self, step_id: str) -> PreloadReport:
        self._require_task()
        self.stm.set_status(step_id, StepStatus.DONE)
        if self.stm.focused() is not None and self.stm.focused().id == step_id:
            self.stm.focus(None)
        return self.limbo.refocus(self.stm, self._rebudget().limbo_tokens)

    def think(self, text: str) -> None:
        self._require_task()
        self.stm.add_reasoning(text)

    def note(self, text: str) -> None:
        self._require_task()
        self.stm.add_note(text)

    def set_profile(self, profile: str | ModelProfile) -> PreloadReport | None:
        """Switch the reasoning model: rebudget and repack Limbo to its window."""
        self.profile = PROFILES[profile] if isinstance(profile, str) else profile
        if self.stm.task is None:
            return None
        return self.limbo.refocus(self.stm, self._rebudget().limbo_tokens)

    def context(self) -> ContextPack:
        self._require_task()
        budget = self._rebudget()
        if self.limbo.used_tokens > budget.limbo_tokens:
            self.limbo.refocus(self.stm, budget.limbo_tokens)
        return assemble(
            self.stm.render(), self.limbo.render(), self.limbo.node_ids, budget, self.counter
        )

    def close(self) -> None:
        self.store.close()
