"""ShortTermMemory: the current task, what should be done and when.

Holds one task, its ordered steps (to-dos) with status, the focused step,
the reasoning chain and notes. Always rendered into the context in full
(the reasoning chain shows its most recent entries). API: context/API.md §3.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, replace

from archive.contracts import Clock, Step, StepStatus, Task, utcnow
from archive.errors import DuplicateId, NoActiveTask, NotFound

OPEN = (StepStatus.TODO, StepStatus.DOING, StepStatus.BLOCKED)


class ShortTermMemory:
    def __init__(self, clock: Clock = utcnow) -> None:
        self._clock = clock
        self._task: Task | None = None
        self._steps: list[Step] = []
        self._focus: str | None = None
        self._reasoning: list[str] = []
        self._notes: list[str] = []
        self._next = 1

    # ------------------------------------------------------------- reading
    @property
    def task(self) -> Task | None:
        return self._task

    @property
    def steps(self) -> list[Step]:
        return [replace(s) for s in self._steps]

    @property
    def reasoning(self) -> list[str]:
        return list(self._reasoning)

    @property
    def notes(self) -> list[str]:
        return list(self._notes)

    def focused(self) -> Step | None:
        return None if self._focus is None else replace(self._find(self._focus))

    def open_steps(self) -> list[Step]:
        return [replace(s) for s in self._steps if s.status in OPEN]

    def _find(self, step_id: str) -> Step:
        for s in self._steps:
            if s.id == step_id:
                return s
        raise NotFound(step_id)

    def _require(self) -> Task:
        if self._task is None:
            raise NoActiveTask("no current task")
        return self._task

    # ------------------------------------------------------------- writing
    def start(self, task: Task, steps: Sequence[Step] = ()) -> Task | None:
        ids = [s.id for s in steps]
        if len(set(ids)) != len(ids):
            raise DuplicateId("duplicate step ids")
        previous = self._task
        if task.created_at is None:
            task = replace(task, created_at=self._clock())
        self._task = task
        self._steps = [replace(s, refs=tuple(s.refs)) for s in steps]
        self._focus = None
        self._reasoning = []
        self._notes = []
        self._next = len(self._steps) + 1
        return previous

    def add_step(
        self,
        text: str,
        refs: Sequence[str] = (),
        step_id: str | None = None,
        position: int | None = None,
    ) -> Step:
        self._require()
        existing = {s.id for s in self._steps}
        if step_id is None:
            while f"s{self._next}" in existing:
                self._next += 1
            step_id = f"s{self._next}"
            self._next += 1
        elif step_id in existing:
            raise DuplicateId(step_id)
        step = Step(step_id, text, StepStatus.TODO, tuple(refs))
        pos = len(self._steps) if position is None else max(0, min(position, len(self._steps)))
        self._steps.insert(pos, step)
        return replace(step)

    def set_status(self, step_id: str, status: StepStatus) -> Step:
        step = self._find(step_id)
        step.status = StepStatus(status)
        return replace(step)

    def move_step(self, step_id: str, position: int) -> None:
        step = self._find(step_id)
        self._steps.remove(step)
        self._steps.insert(max(0, min(position, len(self._steps))), step)

    def focus(self, step_id: str | None) -> Step | None:
        if step_id is None:
            self._focus = None
            return None
        step = self._find(step_id)
        if step.status == StepStatus.TODO:
            step.status = StepStatus.DOING
        self._focus = step_id
        return replace(step)

    def add_reasoning(self, text: str) -> None:
        self._require()
        self._reasoning.append(text)

    def add_note(self, text: str) -> None:
        self._require()
        self._notes.append(text)

    # ----------------------------------------------------------- rendering
    def render(self, max_reasoning: int = 20) -> str:
        task = self._require()
        lines = [f"Task: {task.title} (id={task.id})"]
        if task.instruction:
            lines.append(f"Instruction: {task.instruction}")
        if self._steps:
            lines.append("Plan:")
            for i, s in enumerate(self._steps, 1):
                mark = " <- focus" if s.id == self._focus else ""
                lines.append(f"  {i}. [{s.status}] {s.text} (id={s.id}){mark}")
        if self._reasoning:
            shown = self._reasoning[-max_reasoning:] if max_reasoning > 0 else []
            total = len(self._reasoning)
            head = (
                f"Reasoning (last {len(shown)} of {total}):" if len(shown) < total else "Reasoning:"
            )
            lines.append(head)
            lines.extend(f"  - {r}" for r in shown)
        if self._notes:
            lines.append("Notes:")
            lines.extend(f"  - {n}" for n in self._notes)
        return "\n".join(lines)

    def snapshot(self) -> dict:
        task = self._task
        return {
            "task": None
            if task is None
            else {
                "id": task.id,
                "title": task.title,
                "instruction": task.instruction,
                "refs": list(task.refs),
                "created_at": task.created_at.isoformat() if task.created_at else None,
            },
            "steps": [
                {**asdict(s), "status": str(s.status), "refs": list(s.refs)} for s in self._steps
            ],
            "focus": self._focus,
            "reasoning": list(self._reasoning),
            "notes": list(self._notes),
        }
