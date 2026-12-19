"""T-117 research: compact block headers on top of Limbo v3 (dev splits only).

Every Limbo block starts with `[kind] label (id=...)`. On the public benchmarks the
id is long (`amb:conv-26:S0:T2`) and, with the kind tag, costs about a fifth of a
short turn's tokens. These conditions render the same nodes with a shorter header,
so more nodes fit the same budget. Packing, ranking and relations are v3's own.

  r_render_noid   `[kind] label`         (id dropped)
  r_render_bare   `label`                (id and kind dropped)

Research only: Limbo's renderer is swapped for the duration of each load and
restored after, so nothing outside this module changes.
"""

from __future__ import annotations

from collections.abc import Sequence

import archive.limbo.limbo as limbo_module
from archive.contracts import Node
from evals.conditions import register
from evals.conditions.limbo import LimboCondition, frozen_config


def compact_render(node: Node, relations: Sequence = (), *, kind: bool) -> str:
    lines = [f"[{node.kind}] {node.label}" if kind else node.label]
    if node.text:
        lines.append(f"  {node.text}")
    if relations:
        parts = [
            f"{rel} → {other}" if direction == "out" else f"← {rel} {other}"
            for direction, rel, other in relations
        ]
        lines.append("  relations: " + "; ".join(parts))
    return "\n".join(lines)


class CompactRender(LimboCondition):
    def __init__(self, name: str, *, kind: bool, **config: object) -> None:
        super().__init__(name, **config)
        self.kind = kind

    def _render(self, node: Node, relations: Sequence = (), ref: str | None = None) -> str:
        return compact_render(node, relations, kind=self.kind)

    def load(self, *args, **kwargs):
        original = limbo_module.render_node
        limbo_module.render_node = self._render
        try:
            return super().load(*args, **kwargs)
        finally:
            limbo_module.render_node = original


def _v3(**kw) -> dict:
    return {**frozen_config("limbo_v2_config"), "relations": "auto", **kw}


@register("r_render_noid")
def _noid(**kw):
    return CompactRender("r_render_noid", kind=True, **_v3(**kw))


@register("r_render_bare")
def _bare(**kw):
    return CompactRender("r_render_bare", kind=False, **_v3(**kw))
