"""Canonical rendering of a long-term node for the context window.

Limbo and every eval baseline render nodes with this function, so token
counts are comparable across conditions. Deterministic: same inputs, same
bytes.

    [skill] Run the test suite (id=s12)
      Activate the env, then run pytest -q from the repo root.
      relations: uses → pytest; ← needed by Release checklist
"""

import re
from collections.abc import Callable, Collection, Sequence

from archive.context.assembler import LIMBO_HEADER, STM_HEADER
from archive.contracts import LongTermStore, Node, NodeKind

Relation = tuple[str, str, str]  # (direction "out" | "in", relation, other label)

KINDS = "|".join(k.value for k in NodeKind)
FRAME = "|".join(map(re.escape, (STM_HEADER, LIMBO_HEADER)))
BREAKS = re.compile(r"(\r\n|[\n\r\u2028\u2029])")
_RELATIONS = r"relations: .*[→←]"
_FIRST = re.compile(_RELATIONS)  # the first text line follows the indent of a relations line
_LATER = re.compile(
    rf" {{0,2}}(?:\[(?:{KINDS})\] .*\((?:#\d+|id=[^)]*)\)\s*$|{_RELATIONS}|\(older; newer version: |{FRAME})"
)
QUOTE = "> "  # put before a line of user text that looks like a line of the layout


def quote_lines(text: str, later: Callable[[str], object], first: Callable[[str], object] | None = None) -> str:
    """`text` with QUOTE before every line that `later` (first line: `first`) says would pass
    for part of the layout. Any other text comes back unchanged."""
    parts = BREAKS.split(text)
    for i in range(0, len(parts), 2):
        test = later if i else first
        if test is not None and test(parts[i]):
            parts[i] = QUOTE + parts[i]
    return "".join(parts)


def one_line(name: str) -> str:
    """A name or label cannot start a line of its own."""
    return BREAKS.sub(" ", name)


def node_parts(node: Node) -> tuple[str, str]:
    """A rendered node without relations, as the text before and after its reference."""
    text = f"\n  {quote_lines(node.text, _LATER.match, _FIRST.match)}" if node.text else ""
    return f"[{node.kind}] {one_line(node.label)} (", ")" + text


def render_node(node: Node, relations: Sequence[Relation] = (), ref: str | None = None) -> str:
    """`ref` replaces the node id in the header (Limbo's short ids, ADR-0014)."""
    head, tail = node_parts(node)
    lines = [head + (ref or f"id={node.id}") + tail]
    if relations:
        parts = [
            f"{rel} → {one_line(other)}" if direction == "out" else f"← {rel} {one_line(other)}"
            for direction, rel, other in relations
        ]
        lines.append("  relations: " + "; ".join(parts))
    return "\n".join(lines)


def node_relations(
    store: LongTermStore,
    node_id: str,
    max_relations: int = 4,
    prefer: Collection[str] = (),
) -> list[Relation]:
    """Current edges of a node, best first: neighbours in `prefer` (e.g. other
    loaded nodes) first, then higher weight, then edge id. Labels only."""
    edges = store.edges_of(node_id, "both")
    pref = set(prefer)

    def other(e) -> str:
        return e.dst if e.src == node_id else e.src

    edges.sort(key=lambda e: (other(e) not in pref, -e.weight, e.id))
    chosen = edges[:max_relations]
    labels = {n.id: n.label for n in store.get_nodes({other(e) for e in chosen})}
    return [
        ("out" if e.src == node_id else "in", e.relation, labels.get(other(e), other(e)))
        for e in chosen
    ]
