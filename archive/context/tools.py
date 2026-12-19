"""Model-facing tools over long-term memory (ARCHITECTURE §4).

Specs are OpenAI function-calling JSON. `LTMTools.call` returns a string for
every input and never raises on bad model input ("error: ..." instead).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from archive.context.render import node_relations, render_node
from archive.contracts import (
    AccessReason,
    Embedder,
    LongTermStore,
    NodeKind,
    ScoredId,
    TokenCounter,
)
from archive.embed import embed_queries
from archive.errors import ArchiveError
from archive.tokens import DEFAULT_COUNTER

RRF_K = 60
KINDS = [k.value for k in NodeKind]


NODE_REF = "A node id, or a short reference like #3 shown in the loaded memory."


def _fn(name: str, description: str, props: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


TOOL_SPECS: list[dict] = [
    _fn(
        "ltm_search",
        "Search long-term memory (meaning + keywords). Use when Limbo lacks something.",
        {
            "query": {"type": "string"},
            "k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
            "kinds": {"type": "array", "items": {"type": "string", "enum": KINDS}},
        },
        ["query"],
    ),
    _fn(
        "ltm_node",
        "Read one long-term node with its relations.",
        {"node_id": {"type": "string", "description": NODE_REF}},
        ["node_id"],
    ),
    _fn(
        "ltm_history",
        "A node's versions and when it was read before (historical reference).",
        {"node_id": {"type": "string", "description": NODE_REF}},
        ["node_id"],
    ),
    _fn(
        "ltm_episodes",
        "Search the raw chat log, or list a task's messages.",
        {
            "query": {"type": "string"},
            "task_id": {"type": "string"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
        },
        [],
    ),
    _fn(
        "limbo_pin",
        "Keep a node in Limbo for the rest of this task.",
        {"node_id": {"type": "string", "description": NODE_REF}},
        ["node_id"],
    ),
]


def rrf(*rankings: Sequence[ScoredId], k: int = RRF_K) -> list[ScoredId]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (k + rank)
    out = [ScoredId(i, s) for i, s in scores.items()]
    out.sort(key=lambda h: (-h.score, h.id))
    return out


class LTMTools:
    def __init__(
        self,
        store: LongTermStore,
        embedder: Embedder,
        counter: TokenCounter = DEFAULT_COUNTER,
        limbo=None,
        task_id: Callable[[], str | None] = lambda: None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.counter = counter
        self.limbo = limbo
        self.task_id = task_id

    @property
    def specs(self) -> list[dict]:
        if self.limbo is None:
            return [s for s in TOOL_SPECS if s["function"]["name"] != "limbo_pin"]
        return list(TOOL_SPECS)

    # ---------------------------------------------------------------- core
    def search(
        self, query: str, k: int = 5, kinds: Sequence[NodeKind] | None = None
    ) -> list[ScoredId]:
        if not query.strip() or k <= 0:
            return []
        qv = embed_queries(self.embedder, [query])[0]
        vec = self.store.knn(qv, 2 * k, kinds=kinds)
        txt = self.store.text_search(query, 2 * k, kinds=kinds)
        return rrf(vec, txt)[:k]

    def _block(self, node_id: str, max_relations: int = 4) -> str | None:
        node = self.store.get_node(node_id)
        if node is None:
            return None
        return render_node(node, node_relations(self.store, node_id, max_relations))

    # ------------------------------------------------------------ dispatch
    def call(self, name: str, arguments: dict | str | None) -> str:
        try:
            args: Any = json.loads(arguments) if isinstance(arguments, str) else arguments
        except json.JSONDecodeError as exc:
            return f"error: arguments are not valid JSON ({exc.msg})"
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return "error: arguments must be a JSON object"
        handler = {
            "ltm_search": self._t_search,
            "ltm_node": self._t_node,
            "ltm_history": self._t_history,
            "ltm_episodes": self._t_episodes,
            "limbo_pin": self._t_pin,
        }.get(name)
        if handler is None or (name == "limbo_pin" and self.limbo is None):
            return f"error: unknown tool {name!r}"
        try:
            return handler(**args)
        except TypeError as exc:
            return f"error: bad arguments for {name}: {exc}"
        except (ArchiveError, ValueError) as exc:
            return f"error: {type(exc).__name__}: {exc}"

    def _t_search(self, query: str, k: int = 5, kinds: list[str] | None = None) -> str:
        ks = None if kinds is None else [NodeKind(x) for x in kinds]
        hits = self.search(str(query), max(1, min(int(k), 20)), ks)
        if not hits:
            return "no results"
        self.store.log_access([h.id for h in hits], AccessReason.SEARCH, self.task_id())
        return "\n".join(b for h in hits if (b := self._block(h.id)) is not None)

    def _id(self, node_id) -> str:
        """Full node id for a full id or a short Limbo reference like "#3" (ADR-0014)."""
        return self.limbo.resolve(str(node_id)) if self.limbo is not None else str(node_id)

    def _t_node(self, node_id: str) -> str:
        node_id = self._id(node_id)
        block = self._block(str(node_id), max_relations=8)
        if block is None:
            return f"not found: {node_id}"
        versions = len(self.store.node_history(node_id))
        hist = self.store.access_history(node_id)
        last = hist[-1].at.isoformat() if hist else "never"
        self.store.log_access([node_id], AccessReason.READ, self.task_id())
        return f"{block}\n  versions: {versions}; last read: {last}"

    def _t_history(self, node_id: str) -> str:
        node_id = self._id(node_id)
        versions = self.store.node_history(str(node_id))
        if not versions:
            return f"not found: {node_id}"
        lines = [f"history of {node_id}:"]
        for n in versions:
            end = n.valid_to.isoformat() if n.valid_to else "now"
            lines.append(f"  v{n.version} {n.valid_from.isoformat()} to {end}: {n.label}: {n.text}")
        events = self.store.access_history(node_id)[-20:]
        lines.append(f"reads ({len(events)} most recent):" if events else "reads: none")
        lines.extend(f"  {e.at.isoformat()} {e.reason} task={e.task_id or '-'}" for e in events)
        self.store.log_access([node_id], AccessReason.READ, self.task_id())
        return "\n".join(lines)

    def _t_episodes(
        self, query: str | None = None, task_id: str | None = None, limit: int = 10
    ) -> str:
        limit = max(1, min(int(limit), 50))
        if query:
            hits = self.store.episode_search(str(query), limit * 4 if task_id else limit)
            eps = [self.store.get_episode(h.id) for h in hits]
            eps = [e for e in eps if e is not None and (task_id is None or e.task_id == task_id)]
            eps = eps[:limit]
        else:
            eps = self.store.episodes(task_id=task_id, limit=limit)
        if not eps:
            return "no episodes"
        return "\n".join(f"[{e.occurred_at.isoformat()}] {e.role}: {e.content}" for e in eps)

    def _t_pin(self, node_id: str) -> str:
        node_id = self._id(node_id)
        rep = self.limbo.pin(str(node_id))
        state = "loaded" if node_id in rep.loaded else "pinned (does not fit the budget)"
        return f"ok: {node_id} {state}"
