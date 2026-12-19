"""ArchiveMemoryProvider: Archive's Limbo behind AMB's MemoryProvider interface.

Per isolation unit (a LoCoMo conversation, a LongMemEval question) one SQLite
store is built from the unit's documents with the public-benchmark graph
(evals/amb/graph.py). Each query is a task: Limbo is cleared and preloaded
for it with the budget `compute_budget` gives for the configured window.

What the answer model gets (RAG mode, no k): Limbo's slot exactly as Archive
renders it into an agent's context (`limbo.render()`, render_node blocks in
Limbo order), as one document. It is what the budget counted, so the model
receives the whole budget and nothing more (R5, R6). Retrieval mode (k given)
gets the loaded chat turns as separate documents, best first, for id scoring.

Choices fixed before the scored AMB run (none were tuned on AMB answers):
  window    ARCHIVE_AMB_WINDOW, default 8192 -> a ~4,790-token Limbo budget
  config    ARCHIVE_AMB_CONFIG, default v6: the frozen dev-tuned v1 LimboConfig
            (evals/configs/frozen.json) plus v2 to v5 (ADR-0011, -0013, -0014, -0016);
            v6 = v5 with EmbeddingGemma (ADR-0017)
            vb3.potion = the same recipe with the potion embedder (archive/vb3_potion.py)
            vb3.aio = vB3.AIO: settings from the TOML file named by ARCHIVE_AMB_AIO_TOML
            (default: the built-in defaults = vb3.potion), see archive/vb3_aio.py
            vb3 (alias vb3.gemma) = v7 + BM25 text search + speaker prior (archive/vb3.py, evals/configs/vb3.json):
            gemma, split long turns, BM25 store, no context-enriched index text
  embedder  ARCHIVE_AMB_EMBEDDER, default gemma for v6, v7 and vb3, model2vec for v1 to v5
  cache     ARCHIVE_AMB_EMBED_CACHE, optional: SQLite file of memory vectors keyed by
            embedder id and text (evals/embed_cache.py), shared by every window's run
            and filled ahead of time by `python -m evals.amb.warm`
  rerank    ARCHIVE_AMB_RERANK, default off: two-stage mode, e.g. ARCHIVE_AMB_EMBEDDER=
            model2vec ARCHIVE_AMB_RERANK=gemma (ADR-0017)
Tasks are not archived between questions (archive_tasks=False), so one
question never changes the graph the next one sees.

AMB runs ingest and retrieve in worker threads, several at once. SQLite
connections and Limbo are single-threaded, so every Archive call runs on one
dedicated thread; the answer and judge calls stay concurrent.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from archive import aio2
from archive.context.budget import profile_for_window
from archive.contracts import LimboConfig
from archive.core import MemorySystem
from archive.embed import get_embedder
from evals.amb.graph import UnitGraph, build_unit
from evals.amb.run import stub_optional
from evals.conditions.limbo import frozen_config

stub_optional()  # AMB's provider registry imports qdrant, sentence-transformers, mem0 eagerly
from memory_bench.memory.base import MemoryProvider  # noqa: E402
from memory_bench.models import Document  # noqa: E402

V2 = {"seed_tokens": 250, "backfill_k": 200}


def _embedder(name: str):
    path = os.environ.get("ARCHIVE_AMB_EMBED_CACHE", "")
    if not path:
        return get_embedder(name)
    from evals.embed_cache import CachedEmbedder

    return CachedEmbedder(name, path)


@dataclass
class _Unit:
    ms: MemorySystem
    graph: UnitGraph


ALIASES = {"vb3.gemma": "vb3"}  # vB3.gemma is the frozen vB3 under its final name
VB3_FAMILY = ("vb3", "vb3.potion", "vb3.aio")  # BM25 store, split long turns


def limbo_config(name: str) -> LimboConfig:
    name = ALIASES.get(name, name)
    if name not in ("v1", "v2", "v3", "v4", "v5", "v6", "v7", *VB3_FAMILY):
        raise ValueError(
            f"ARCHIVE_AMB_CONFIG must be v1 to v7, vb3, vb3.gemma, vb3.potion or vb3.aio, not {name!r}"
        )
    v3 = {**V2, "relations": "auto"}  # ADR-0013
    v4 = {**v3, "ids": "short"}  # ADR-0014; v5 = v4 + split long turns (ADR-0016, graph)
    # v6 = v5 + EmbeddingGemma (ADR-0017, the embedder default below)
    # v7 candidate (T-125, not frozen): v6 + value-per-token packing, dates resolved
    # and the slot rendered in time order
    v7 = {**v4, "cost_alpha": 0.75, "resolve_dates": True, "order": "time"}
    if name == "vb3.aio":
        from archive.vb3_aio import build_config, resolve

        s, _ = resolve(os.environ.get("ARCHIVE_AMB_AIO_TOML") or None)
        return build_config(s)
    if name in ("vb3", "vb3.potion"):  # the same values as archive.vb3.CONFIG (one constant)
        from archive.vb3 import CONFIG

        floor = float(os.environ.get("ARCHIVE_AMB_FLOOR", "0") or 0)  # T-117 experiment
        return replace(CONFIG, relevance_floor=floor)
    extra = {"v2": V2, "v3": v3, "v4": v4, "v5": v4, "v6": v4, "v7": v7}.get(name, {})
    floor = float(os.environ.get("ARCHIVE_AMB_FLOOR", "0") or 0)  # T-117 experiment
    return LimboConfig(**{**frozen_config(), **extra, "relevance_floor": floor})


class ArchiveMemoryProvider(MemoryProvider):
    name = "archive"
    kind = "local"
    link = "https://github.com/BL4z3es/Archive"
    concurrency = 4  # queries in flight; Archive itself runs on one thread

    def __init__(self) -> None:
        self.window = int(os.environ.get("ARCHIVE_AMB_WINDOW", "8192"))
        raw_name = os.environ.get("ARCHIVE_AMB_CONFIG", "v6")
        self.config_name = ALIASES.get(raw_name, raw_name)
        self.config = limbo_config(self.config_name)
        self.aio = None
        if self.config_name == "vb3.aio":
            from archive.vb3_aio import EMBEDDER_NAMES, check_combination, resolve

            self.aio, _ = resolve(os.environ.get("ARCHIVE_AMB_AIO_TOML") or None)
            check_combination(self.aio)
            default = EMBEDDER_NAMES[self.aio["embedder"]]
        else:
            default = "gemma" if self.config_name in ("v6", "v7", "vb3") else "model2vec"
        self.embedder_name = os.environ.get("ARCHIVE_AMB_EMBEDDER", default)
        self.rerank_name = os.environ.get("ARCHIVE_AMB_RERANK", "")
        self.description = (
            f"Archive three-tier memory: Limbo preload ({self.config_name}, frozen dev config) "
            f"over a heuristic chat graph in SQLite, {self.embedder_name} embeddings"
            f"{f' reranked by {self.rerank_name}' if self.rerank_name else ''}, "
            f"budget from a {self.window}-token window."
        )
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="archive")
        self._embedder = None
        self._reranker = None
        self._dir: Path | None = None
        self._docs: dict[str, list[Document]] = defaultdict(list)
        self._units: dict[str, _Unit] = {}

    # ---------------------------------------------------------- threading
    def _on_thread(self, fn, *args):
        return self._pool.submit(fn, *args).result()

    async def async_ingest(self, documents: list[Document]) -> None:
        await asyncio.wrap_future(self._pool.submit(self._ingest, documents))

    async def async_retrieve(self, query, k=None, user_id=None, query_timestamp=None, filters=None):
        fut = self._pool.submit(self._retrieve, query, k, user_id)
        return await asyncio.wrap_future(fut)

    # ---------------------------------------------------------- lifecycle
    def prepare(self, store_dir: Path, unit_ids: set[str] | None = None, reset: bool = True):
        self._dir = Path(store_dir) / "archive"
        if reset and self._dir.exists():
            shutil.rmtree(self._dir)  # benchmark scratch files, not memory
        self._dir.mkdir(parents=True, exist_ok=True)

    def cleanup(self) -> None:
        for unit in self._units.values():
            self._on_thread(unit.ms.close)
        self._units.clear()
        self._pool.shutdown(wait=True)

    # ------------------------------------------------------------- ingest
    def ingest(self, documents: list[Document]) -> None:
        self._on_thread(self._ingest, documents)

    def _ingest(self, documents: list[Document]) -> None:
        if self._embedder is None:
            self._embedder = _embedder(self.embedder_name)
            if self.rerank_name:
                self._reranker = get_embedder(self.rerank_name)
        if self._dir is None:
            self.prepare(Path(os.environ.get("ARCHIVE_AMB_DIR", ".archive-amb")))
        touched = []
        for doc in documents:
            key = doc.user_id or ""
            self._docs[key].append(doc)
            touched.append(key)
        for key in dict.fromkeys(touched):
            self._build(key)

    def _build(self, key: str) -> None:
        old = self._units.pop(key, None)
        if old is not None:
            old.ms.close()
        graph = build_unit(
            key or "all", self._docs[key],
            split=self.config_name in ("v5", "v6", "v7", *VB3_FAMILY)
            and (self.aio is None or self.aio["split_long_turns"]),
        )
        world = graph.world
        path = self._dir / f"{uuid.uuid4().hex}.sqlite3"
        texts, extras = [n.embed_text() for n in world.nodes], {}
        if self.aio is not None and self.aio["context_index"] != "off":
            from evals.ctxindex import index_plan

            plan = index_plan(world, self.aio["context_index"])
            texts = [plan[n.id][0] if n.id in plan else t for n, t in zip(world.nodes, texts, strict=True)]
            extras = {i: x for i, (_, x) in plan.items() if x}
        if self.config_name in VB3_FAMILY:  # BM25 store (MemorySystem.open takes no text-rank options)
            from archive.ltm.sqlite_store import SQLiteLTM
            from archive.vb3 import BM25
            from archive.vb3_aio import store_options

            opts = store_options(self.aio) if self.aio else BM25
            ms = MemorySystem(
                SQLiteLTM(str(path), self._embedder.embedder_id, **opts), self._embedder,
                profile_for_window(self.window), limbo_config=self.config,
                archive_tasks=False, reranker=self._reranker,
            )  # fmt: skip
        else:
            ms = MemorySystem.open(
                str(path), self._embedder, profile_for_window(self.window),
                limbo_config=self.config, archive_tasks=False, rerank=self._reranker,
            )  # fmt: skip
        if self.aio is not None:
            from archive.vb3_aio import compact_config

            ms.limbo.compact_cfg = compact_config(self.aio)
        if self.aio is not None and aio2.level_of(self.aio) != "off":
            from archive.rerank import CrossEncoder
            from archive.vb3_aio import cross_encoder_files

            onnx, tok = cross_encoder_files(self.aio)
            ms.limbo.cross_encoder = CrossEncoder(onnx, tok)
        vectors = self._embedder.embed(texts)
        for node, vec in zip(world.nodes, vectors, strict=True):
            ms.store.add_node(node, vec, index_extra=extras.get(node.id, ""))
        for edge in world.edges:
            ms.store.add_edge(edge)
        for ep in world.episodes:
            ms.store.add_episode(ep)
        self._units[key] = _Unit(ms, graph)

    # ----------------------------------------------------------- retrieve
    def retrieve(self, query, k=None, user_id=None, query_timestamp=None, filters=None):
        return self._on_thread(self._retrieve, query, k, user_id)

    def _retrieve(self, query: str, k: int | None, user_id: str | None):
        unit = self._units.get(user_id or "")
        if unit is None:
            return [], {"error": f"no documents ingested for unit {user_id!r}"}
        t0 = time.perf_counter()
        report = unit.ms.start_task(query.strip() or "(empty question)")
        ms_preload = (time.perf_counter() - t0) * 1000.0
        g = unit.graph
        turns = [n for n in report.loaded if n in g.doc_of]
        sources = sorted({g.doc_of[n] for n in turns})
        if k is None:
            slot = unit.ms.limbo.render()
            docs = [Document(id=f"limbo:{user_id}", content=slot, user_id=user_id,
                             source_ids=sources)] if slot else []  # fmt: skip
        else:
            docs = []
            for nid in turns[:k]:
                node = unit.ms.store.get_node(nid)
                docs.append(Document(
                    id=g.doc_of[nid], content=f"{node.label}: {node.text}", user_id=user_id,
                    timestamp=g.when_of[nid].isoformat(), source_ids=[g.doc_of[nid]],
                ))  # fmt: skip
        stats: dict[str, Any] = {
            "unit": user_id, "query": query, "window": self.window, "config": self.config_name,
            "budget_tokens": report.budget_tokens, "used_tokens": report.used_tokens,
            "loaded_nodes": len(report.loaded), "loaded_turns": len(turns),
            "loaded_sessions": len(sources),
            "preload_ms": round(ms_preload, 2),
        }  # fmt: skip
        with open(self._dir / "retrieve-log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(stats, ensure_ascii=False) + "\n")
        # No raw response: AMB's LoCoMo/LongMemEval prompts send json.dumps(raw) to the
        # answer model *instead of* the context when raw is set (dataset.build_rag_prompt).
        return docs, None
