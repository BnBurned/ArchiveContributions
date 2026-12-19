"""Benchmark world: a long-term graph, chat history and a task sequence with
gold annotations. Frozen contract between the generator, the runner and every
condition (baselines and Limbo)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from archive.contracts import Edge, Episode, Node, Step, Task

# Gold tags: why a node is needed and how hard it is to find.
TAG_DIRECT = "direct"  # named in the task/step text
TAG_SEMANTIC = "semantic"  # paraphrase of the goal, little lexical overlap
TAG_MULTIHOP = "multihop"  # >= 2 edges from any directly named node
TAG_CROSSLINGUAL = "crosslingual"  # node language differs from the task's
TAG_SKILL = "skill"  # a how-to node


@dataclass(frozen=True)
class BenchTask:
    task: Task
    steps: tuple[Step, ...]
    gold: frozenset[str]  # nodes the task needs at task start
    step_gold: dict[str, frozenset[str]]  # step id -> nodes that step needs
    gold_tags: dict[str, frozenset[str]]  # node id -> tags (keys cover gold)
    lang: str  # "tr" | "en"
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class World:
    seed: int
    suite: str
    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]
    episodes: tuple[Episode, ...]  # chat history, ascending occurred_at
    tasks: tuple[BenchTask, ...]  # run in this order
    meta: dict[str, Any] = field(default_factory=dict)
