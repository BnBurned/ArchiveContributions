"""Canonical rendering of a long-term node for the context window.

Limbo and every eval baseline render nodes with this function, so token
counts are comparable across conditions. Deterministic: same inputs, same
bytes.

    [skill] Run the test suite (id=s12)
      Activate the env, then run pytest -q from the repo root.
      relations: uses → pytest; ← needed by Release checklist
"""

from collections.abc import Collection, Sequence

from archive.contracts import LongTermStore, Node

Relation = tuple[str, str, str]  # (direction "out" | "in", relation, other label)


def render_node(node: Node, relations: Sequence[Relation] = (), ref: str | None = None) -> str:
    """`ref` replaces the node id in the header (Limbo's short ids, ADR-0014)."""
    lines = [f"[{node.kind}] {node.label} ({ref or f'id={node.id}'})"]
    if node.text:
        lines.append(f"  {node.text}")
    if relations:
        parts = [
            f"{rel} → {other}" if direction == "out" else f"← {rel} {other}"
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
