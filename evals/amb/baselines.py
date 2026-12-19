"""AMB's bm25 and qdrant baselines, made safe for concurrent isolation units.

AMB runs one isolation unit at a time by default. `evals.amb.run` raises that with
OMB_UNIT_CONCURRENCY so LongMemEval (one unit per question) does not wait on the LLM
one question at a time. Two stock baselines assume one unit at a time:

  bm25    keeps a single chunk list per process; each ingest replaces it, so a unit
          still answering finds its chunks gone (IndexError, or a fallback to another
          unit's index).
  qdrant  writes through qdrant-client's local SQLite store, which is not safe for
          concurrent use (sqlite3 InterfaceError).

The subclasses keep the stock scoring exactly: bm25 ranks a unit's own chunks with the
same tokenisation and BM25Okapi that the stock provider uses for a user-scoped query;
qdrant serialises store access with a lock. Registered under the stock names.

Both run ingest and retrieve on a dedicated thread, as Archive's provider does: the
stock async wrappers use asyncio's default executor, which the harness also uses for
every answer and judge call, so under NVIDIA rate limiting those threads sleep in
backoff and a search waited minutes for a free thread (T-124, 2026-12-13: Qdrant
retrieves of ~250 s with the CPU idle). Scheduling only; scoring is unchanged.
"""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

from memory_bench.memory.bm25 import BM25MemoryProvider
from memory_bench.memory.hybrid_search import HybridSearchMemoryProvider
from memory_bench.models import Document
from memory_bench.utils import chunk_text
from rank_bm25 import BM25Okapi


class _OwnThread:
    """Run the provider's own work on a dedicated thread (see module docstring)."""

    _pool: ThreadPoolExecutor | None = None

    def _own(self, fn, *args):
        cls = type(self)
        if cls._pool is None:
            cls._pool = ThreadPoolExecutor(1, thread_name_prefix=cls.__name__)
        return asyncio.wrap_future(cls._pool.submit(fn, *args))

    async def async_ingest(self, documents: list[Document]) -> None:
        return await self._own(self.ingest, documents)

    async def async_retrieve(self, query, k=10, user_id=None, query_timestamp=None, filters=None):
        if filters is not None and getattr(self, "supports_filters", False):
            return await self._own(self.retrieve, query, k, user_id, query_timestamp, filters)
        return await self._own(self.retrieve, query, k, user_id, query_timestamp)


class UnitSafeBM25(_OwnThread, BM25MemoryProvider):
    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._by_user: dict[str | None, list[Document]] = {}

    def ingest(self, documents: list[Document]) -> None:
        fresh: dict[str | None, list[Document]] = {}
        for doc in documents:
            for chunk in chunk_text(doc.content):
                fresh.setdefault(doc.user_id, []).append(
                    Document(id=doc.id, content=chunk, user_id=doc.user_id)
                )
        with self._lock:
            self._by_user.update(fresh)  # like the stock ingest: a unit's chunks are replaced
            self._index = True  # marks "ingested" for the stock retrieve guard

    def retrieve(self, query, k=10, user_id=None, query_timestamp=None):
        with self._lock:
            if user_id is not None and user_id in self._by_user:
                chunks = self._by_user[user_id]
            else:
                chunks = [c for cs in self._by_user.values() for c in cs]
        if not chunks:
            raise RuntimeError("No documents ingested yet")
        index = BM25Okapi([c.content.lower().split() for c in chunks])
        scores = index.get_scores(query.lower().split())
        top_k = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [chunks[i] for i in top_k], None


class UnitSafeHybridSearch(_OwnThread, HybridSearchMemoryProvider):
    _store_lock = threading.RLock()

    def ingest(self, documents: list[Document]) -> None:
        with self._store_lock:
            return super().ingest(documents)

    def retrieve(self, *args, **kwargs):
        with self._store_lock:
            return super().retrieve(*args, **kwargs)
