"""Archive vB3: the team's frozen v7 (EmbeddingGemma) plus the vB2 retrieval features that
helped on top of it in dev (see evals/configs/vb3.json for the measured settings and why).

    from archive.vb3 import VB3Memory
    mem = VB3Memory.open("brain.sqlite3", window=8192)       # path None: in memory
    mem.add_session("2023-05-08", [("Ada", "I adopted a cat yesterday."), ("Can", "Name?")])
    print(mem.recall("What pet did Ada adopt?"))

vB3 = v7 (limbo_v4 settings + value-per-token packing + resolved relative dates + slot in time
order) + BM25 text search + speaker prior. No LLM, no cross-encoder, no learned scorer, no
context-enriched index text (those were measured and dropped).

Reuses archive.vb2.VB2Memory for recall/load/close. Differences to vB2: gemma embeddings,
turns longer than TEXT_CAP are split into parts (as the benchmark graph does), every turn
carries its own timestamp (attrs["at"], so date resolution and time order work), and the
index text is the node's own embed text. As in vB2 there are no "mentions" edges.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from archive.context.budget import profile_for_window
from archive.contracts import Edge, LimboConfig, Node, NodeKind
from archive.core import MemorySystem
from archive.embed import get_embedder
from archive.ltm import InMemoryLTM
from archive.vb2 import BM25, VB2Memory
from evals.ctxindex import index_plan
from evals.public.common import TEXT_CAP, split_text

VERSION = "vB3"
EMBEDDER = "gemma"
# v7 as the AMB provider defines it (evals/amb/provider.py limbo_config("v7"))
V7 = {
    "expand_decay": 0.1, "backfill_k": 200, "seed_tokens": 250, "relations": "auto",
    "ids": "short", "cost_alpha": 0.75, "resolve_dates": True, "order": "time",
}  # fmt: skip
ADDED = {"speaker_bonus": 0.2, "speaker_penalty": 0.1}
CONFIG = LimboConfig(**{**V7, **ADDED})
__all__ = ["BM25", "CONFIG", "EMBEDDER", "TEXT_CAP", "VERSION", "VB3Memory"]


class VB3Memory(VB2Memory):
    # Subclasses (vB3.potion, AIO) change these; the values here are vB3.gemma.
    CONFIG = CONFIG
    EMBEDDER = EMBEDDER
    ctx_index = "off"  # "prev": index text carries the previous turn (evals/ctxindex.py)
    split_long_turns = True

    @classmethod
    def open(
        cls, path: str | None = None, *, window: int = 8192, embedder: str | None = None
    ) -> VB3Memory:
        """`window`: the context window of the answering model, in tokens."""
        emb = get_embedder(embedder or cls.EMBEDDER)
        if path is None:
            store = InMemoryLTM(emb.embedder_id, **BM25)
        else:
            from archive.ltm.sqlite_store import SQLiteLTM

            store = SQLiteLTM(path, emb.embedder_id, **BM25)
        # questions are not archived as task nodes: recall must not change the memory
        return cls(
            MemorySystem(
                store, emb, profile_for_window(window), limbo_config=cls.CONFIG, archive_tasks=False
            )
        )

    def add_session(
        self, date: str, turns: Iterable[tuple[str, str]], *, sid: str | None = None
    ) -> list[str]:
        """One conversation session. `date`: YYYY-MM-DD or an ISO timestamp; turns are
        (speaker, text). A turn longer than TEXT_CAP characters becomes consecutive parts
        (ids end in "#p2", "#p3", ...); returns the ids of all stored nodes in order."""
        turns = [(who, text) for who, text in turns if text and text.strip()]
        if not turns:
            return []
        when = datetime.fromisoformat(date)
        when = when if when.tzinfo else when.replace(tzinfo=UTC)
        day = f"{when:%Y-%m-%d}"
        store = self.system.store
        sid = sid or f"s{uuid.uuid4().hex[:12]}"
        session = Node(sid, NodeKind.ENTITY, f"session {day}", "", "en")
        nodes: list[Node] = []
        for i, (who, text) in enumerate(turns):
            parts = split_text(text) if self.split_long_turns else [text[:TEXT_CAP]]
            for k, part in enumerate(parts, 1):
                nid = f"{sid}:{i:05d}" + (f"#p{k}" if k > 1 else "")
                label = f"{who} @ {day}" + (f" (part {k}/{len(parts)})" if len(parts) > 1 else "")
                at = (when + timedelta(seconds=i, milliseconds=k - 1)).isoformat()
                nodes.append(Node(nid, NodeKind.MEMORY, label, part, "en", {"at": at}))
        texts = [n.embed_text() for n in nodes]
        extras: dict[str, str] = {}
        if self.ctx_index != "off":  # same rule as the benchmark harness (evals/ctxindex.py)
            nxt = [Edge("", a.id, b.id, "next", 0.5) for a, b in zip(nodes, nodes[1:], strict=False)]
            plan = index_plan(SimpleNamespace(nodes=nodes, edges=nxt), self.ctx_index)
            texts = [plan[n.id][0] for n in nodes]
            extras = {i: x for i, (_, x) in plan.items() if x}
        vectors = self.system.embedder.embed([session.embed_text()] + texts)
        store.add_node(session, vectors[0])
        for j, node in enumerate(nodes):
            store.add_node(node, vectors[j + 1], index_extra=extras.get(node.id, ""))
            store.add_edge(Edge(f"{node.id}>in", node.id, sid, "in session", 0.5))
            if j:
                store.add_edge(Edge(f"{node.id}>next", nodes[j - 1].id, node.id, "next", 0.5))
        return [n.id for n in nodes]
