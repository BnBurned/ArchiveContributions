"""Speaker prior for Limbo (phase 4 S). No LLM, no network, not benchmark specific.

A conversation memory node says who spoke: `attrs["speaker"]` or the label prefix
"<speaker> @ <date>". The distinct speaker names of the store are collected once (cached
per store size). When a query names exactly one of them (full name or first name,
case-insensitive, whole word), turns of that speaker get a score bonus and, optionally,
other speakers' turns a small penalty.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from archive.contracts import Node, NodeKind
from archive.limbo.qexpand import STOP

MAX_SPEAKERS = 50  # a store with more distinct speakers is not a dialogue: prior disabled


def speaker_of(node: Node) -> str:
    who = node.attrs.get("speaker") if node.attrs else None
    if who:
        return str(who).strip()
    head, sep, _ = node.label.partition(" @ ")
    return head.strip() if sep else ""


def collect(nodes: Iterable[Node]) -> dict[str, str]:
    """node id -> speaker for MEMORY nodes that have one."""
    return {n.id: s for n in nodes if n.kind == NodeKind.MEMORY and (s := speaker_of(n))}


def names(speakers: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """speaker -> lowercase match names (full name and first name)."""
    out: dict[str, tuple[str, ...]] = {}
    for s in sorted(set(speakers)):
        full = " ".join(s.lower().split())
        first = full.split()[0] if full else ""
        cand = [full] + ([first] if first != full and len(first) > 1 and first not in STOP else [])
        out[s] = tuple(c for c in cand if c)
    return out


def mentioned(query: str, speaker_names: dict[str, tuple[str, ...]]) -> str | None:
    """The one speaker the query names, else None (zero or several)."""
    q = " ".join(query.lower().split())
    hit = [
        s for s, ns in speaker_names.items()
        if any(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", q) for n in ns)
    ]  # fmt: skip
    return hit[0] if len(hit) == 1 else None
