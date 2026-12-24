"""Disk cache for embeddings in eval runs (T-118), so long runs survive restarts.

`python -m evals.run --embedder "cache:<name>"` wraps `get_embedder(<name>)`. Vectors are
stored in SQLite under `ARCHIVE_EMBED_CACHE` (default `.embed-cache.sqlite3`), keyed by
the embedder id and the text, so a restarted run re-embeds only what it had not reached.
Research tooling only: Archive itself never uses it.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
from collections.abc import Sequence

import numpy as np

from evals.embedders import get_embedder


class CachedEmbedder:
    def __init__(self, name: str, path: str | None = None) -> None:
        self._inner = get_embedder(name)
        self.embedder_id = self._inner.embedder_id
        self.dim = self._inner.dim
        self._path = path or os.environ.get("ARCHIVE_EMBED_CACHE", ".embed-cache.sqlite3")
        self._db = sqlite3.connect(self._path, timeout=120, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS vec (key TEXT PRIMARY KEY, v BLOB NOT NULL)")
        self._db.commit()

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.embedder_id}\0{text}".encode()).hexdigest()

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return self._cached(texts, "", self._inner.embed)

    def __getattr__(self, name: str):
        # query mode only when the wrapped embedder has one (archive.embed.embed_queries)
        if name == "embed_query" and hasattr(self._inner, "embed_query"):
            return lambda texts: self._cached(texts, "query\0", self._inner.embed_query)
        raise AttributeError(name)

    def _cached(self, texts: Sequence[str], mode: str, fn) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        keys = [self._key(mode + t) for t in texts]
        found: dict[str, np.ndarray] = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i : i + 500]
            marks = ",".join("?" * len(chunk))
            for k, v in self._db.execute(f"SELECT key, v FROM vec WHERE key IN ({marks})", chunk):
                found[k] = np.frombuffer(v, dtype=np.float32)
        missing = [i for i, k in enumerate(keys) if k not in found]
        if missing:
            new = fn([texts[i] for i in missing])
            rows = [(keys[i], new[j].astype(np.float32).tobytes()) for j, i in enumerate(missing)]
            self._db.executemany("INSERT OR REPLACE INTO vec VALUES (?, ?)", rows)
            self._db.commit()
            for j, i in enumerate(missing):
                found[keys[i]] = new[j]
        return np.stack([found[k] for k in keys]).astype(np.float32)


class ShrunkEmbedder:
    """Storage-size research (T-125): vectors as a compact store would keep them.

    Truncates to the first `dims` components (EmbeddingGemma is Matryoshka-trained),
    re-normalises, then quantises to `bits` per component and back: 8 = int8 with one
    float scale per vector, 1 = sign bits, 32 = no quantisation. Queries get the same
    treatment, so dot products are what a compact store would compute."""

    def __init__(self, inner, dims: int, bits: int) -> None:
        if bits not in (1, 8, 32):
            raise ValueError("bits must be 1, 8 or 32")
        self._inner, self.dims, self.bits = inner, dims, bits
        self.embedder_id = f"{inner.embedder_id}|shrink:{dims}:{bits}"
        self.dim = dims

    def _shrink(self, v: np.ndarray) -> np.ndarray:
        v = v[:, : self.dims].astype(np.float32)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        if self.bits == 8:
            scale = np.maximum(np.abs(v).max(axis=1, keepdims=True), 1e-12) / 127.0
            v = np.round(v / scale).clip(-127, 127) * scale
        elif self.bits == 1:
            v = np.where(v >= 0, 1.0, -1.0).astype(np.float32)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        return v.astype(np.float32)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return self._shrink(self._inner.embed(texts))

    def __getattr__(self, name: str):
        if name == "embed_query" and hasattr(self._inner, "embed_query"):
            return lambda texts: self._shrink(self._inner.embed_query(texts))
        raise AttributeError(name)
