"""AMB documents -> an Archive World, with the graph of evals/public/common.py.

An AMB document is one chat session. LoCoMo and LongMemEval store its turns as
a JSON list ({"speaker", "text", "blip_caption"} or {"role", "content"}); any
other document is split into paragraph chunks of at most TEXT_CAP characters.
Building through `build_world` keeps the graph identical to the one behind the
published retrieval numbers (docs/RESULTS.md). Duck-typed: no AMB import.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from evals.bench.world import World
from evals.public.common import FALLBACK_START, TEXT_CAP, Session, Stats, Turn, build_world


class AMBDocument(Protocol):
    id: str
    content: str
    timestamp: str | None


@dataclass(frozen=True)
class UnitGraph:
    world: World
    doc_of: dict[str, str]  # turn node id -> AMB document id
    when_of: dict[str, datetime]  # turn node id -> session time


def _when(raw: str | None, k: int) -> datetime:
    if raw:
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            pass
    return FALLBACK_START + timedelta(days=k)


def _turn(t: Any) -> tuple[str, str] | None:
    if not isinstance(t, dict):
        return None
    speaker = str(t.get("speaker") or t.get("role") or "speaker")
    text = str(t.get("text") or t.get("content") or "")
    if t.get("blip_caption"):
        text += f" [shares an image: {t['blip_caption']}]"
    return (speaker, text) if text.strip() else None


def _chunks(text: str) -> list[str]:
    out: list[str] = []
    for para in (p.strip() for p in text.split("\n\n")):
        while para:
            out.append(para[:TEXT_CAP])
            para = para[TEXT_CAP:].strip()
    return out


def turns_of(content: str) -> list[tuple[str, str]]:
    """(speaker, text) pairs of one AMB document."""
    try:
        data = json.loads(content)
    except (ValueError, TypeError):
        data = None
    if isinstance(data, list):  # a chat session, possibly empty
        return [x for x in (_turn(t) for t in data) if x is not None]
    return [("document", c) for c in _chunks(content or "")]


def build_unit(unit: str, docs: list[AMBDocument], split: bool = True) -> UnitGraph:
    sessions: list[Session] = []
    doc_of: dict[str, str] = {}
    when_of: dict[str, datetime] = {}
    for k, doc in enumerate(docs):
        when = _when(doc.timestamp, k)
        s = Session(f"amb:{unit}:S{k}", f"session {doc.id} {when:%Y-%m-%d}", when)
        for i, (speaker, text) in enumerate(turns_of(doc.content)):
            nid = f"amb:{unit}:S{k}:T{i}"
            s.turns.append(Turn(nid, speaker, text))
            doc_of[nid], when_of[nid] = doc.id, when
        sessions.append(s)
    world = build_world("amb", 0, sessions, [], {"id": unit}, Stats(), split=split)
    return UnitGraph(world, doc_of, when_of)
