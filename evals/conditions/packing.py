"""Shared first-fit packer: renders exactly like Limbo (render_node +
node_relations(prefer=ranked)), counts block + "\\n", skips what does not fit."""

from __future__ import annotations

from collections.abc import Sequence

from archive.context.render import node_relations, render_node
from archive.contracts import LongTermStore, TokenCounter


def pack(
    store: LongTermStore, ranked_ids: Sequence[str], budget: int, counter: TokenCounter
) -> tuple[list[str], str]:
    prefer = set(ranked_ids)
    ids: list[str] = []
    blocks: list[str] = []
    used = 0
    seen: set[str] = set()
    for nid in ranked_ids:
        if nid in seen:
            continue
        seen.add(nid)
        node = store.get_node(nid)
        if node is None:
            continue
        block = render_node(node, node_relations(store, nid, 4, prefer))
        tokens = counter.count(block + "\n")
        if used + tokens > budget:
            continue
        ids.append(nid)
        blocks.append(block)
        used += tokens
    return ids, "\n".join(blocks)


def pack_lines(lines: Sequence[str], budget: int, counter: TokenCounter) -> tuple[list[int], str]:
    """First-fit over plain text lines; returns indices of included lines."""
    idx: list[int] = []
    out: list[str] = []
    used = 0
    for i, line in enumerate(lines):
        tokens = counter.count(line + "\n")
        if used + tokens > budget:
            continue
        idx.append(i)
        out.append(line)
        used += tokens
    return idx, "\n".join(out)
