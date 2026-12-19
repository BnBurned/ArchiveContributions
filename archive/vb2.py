"""Archive vB2: one ready memory system with fixed settings.

    from archive.vb2 import VB2Memory
    mem = VB2Memory.open()                       # in memory; open("brain.sqlite3") persists
    mem.add_session("2023-05-08", [("Ada", "I adopted a cat yesterday."), ("Can", "What name?")])
    print(mem.recall("What pet did Ada adopt?"))

vB2 = limbo_v4 + BM25 text search + context-enriched index text (previous turn) + speaker
prior + learned feature scorer. No LLM and no cross-encoder at write or recall time.

Difference from the benchmark harness (evals/public/common.py): the harness also links turns
to shared-term entity nodes ("mentions" edges); this helper writes only "next" and
"in session" edges.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from pathlib import Path

from archive.context.budget import profile_for_window
from archive.contracts import Edge, LimboConfig, Node, NodeKind
from archive.core import MemorySystem
from archive.embed import get_embedder
from archive.ltm import InMemoryLTM

VERSION = "vB2"
PREV_WORDS = 25  # words of the previous turn added to the index text (never shown)
BM25 = {"text_rank": "bm25", "bm25_k1": 1.2, "bm25_b": 0.75}
CONFIG = LimboConfig(
    expand_decay=0.1,
    backfill_k=200,
    seed_tokens=250,
    relations="auto",
    ids="short",
    speaker_bonus=0.2,
    speaker_penalty=0.1,
    ltr_pool=100,
    ltr_mode="rrf",
    ltr_model=str(Path(__file__).with_name("vb2_model.json")),
)


def index_text(speaker: str, date: str, text: str, previous: str = "") -> tuple[str, str]:
    """(text to embed, extra BM25 words): same as evals/ctxindex.py mode "prev"."""
    head = f"[{speaker}, {date}] "
    ctx = " ".join(previous.split()[:PREV_WORDS])
    return (f"{head}{ctx} || {text}", ctx) if ctx else (f"{head}{text}", "")


class VB2Memory:
    def __init__(self, system: MemorySystem) -> None:
        self.system = system

    @classmethod
    def open(
        cls, path: str | None = None, *, window: int = 8192, embedder: str = "model2vec"
    ) -> VB2Memory:
        """`window`: the context window of the answering model, in tokens."""
        emb = get_embedder(embedder)
        if path is None:
            store = InMemoryLTM(emb.embedder_id, **BM25)
        else:
            from archive.ltm.sqlite_store import SQLiteLTM

            store = SQLiteLTM(path, emb.embedder_id, **BM25)
        # questions are not archived as task nodes: recall must not change the memory
        return cls(
            MemorySystem(
                store, emb, profile_for_window(window), limbo_config=CONFIG, archive_tasks=False
            )
        )

    def add_session(self, date: str, turns: Iterable[tuple[str, str]]) -> list[str]:
        """Store one conversation session: `date` is YYYY-MM-DD, turns are (speaker, text)."""
        store = self.system.store
        turns = list(turns)
        if not turns:
            return []
        sid = f"s{uuid.uuid4().hex[:12]}"
        label = f"session {date}"
        plans = [
            index_text(who, date, text, turns[i - 1][1] if i else "")
            for i, (who, text) in enumerate(turns)
        ]
        vectors = self.system.embedder.embed([label] + [p[0] for p in plans])
        store.add_node(Node(sid, NodeKind.ENTITY, label), vectors[0])
        ids: list[str] = []
        for i, ((who, text), (_, extra)) in enumerate(zip(turns, plans, strict=True)):
            nid = f"{sid}:{i:05d}"
            node = Node(nid, NodeKind.MEMORY, f"{who} @ {date}", text, attrs={"at": date})
            store.add_node(node, vectors[i + 1], index_extra=extra)
            store.add_edge(Edge(f"{nid}>in", nid, sid, "in session", 0.5))
            if ids:
                store.add_edge(Edge(f"{nid}>next", ids[-1], nid, "next", 0.5))
            ids.append(nid)
        return ids

    def load(self, question: str) -> tuple[str, ...]:
        """Node ids put in Limbo for this question."""
        self.system.start_task(question)
        return self.system.limbo.node_ids

    def recall(self, question: str) -> str:
        """The memory block to put in front of the answering model."""
        self.load(question)
        return self.system.limbo.render()

    def close(self) -> None:
        self.system.close()
