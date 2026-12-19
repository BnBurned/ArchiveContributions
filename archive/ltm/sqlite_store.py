"""SQLiteLTM: persistent long-term memory in one SQLite file.

Layout and behaviour: context/DATA_MODEL.md. Semantics match the reference
InMemoryLTM; tests/contract/test_ltm_contract.py runs against both.
Nothing is overwritten or deleted (R4): node updates add versions, edges
are closed, episodes and access events are append-only.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter
from bisect import insort
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from archive.casefold import fold, tokens
from archive.ltm import textrank
from archive.contracts import (
    AccessEvent,
    AccessReason,
    Clock,
    Edge,
    Episode,
    Node,
    NodeKind,
    ScoredId,
    Vector,
    utcnow,
)
from archive.errors import ConfigError, DuplicateId, EmbedderMismatch, NotFound
from archive.ltm.memory_store import DIRECTIONS, _index_of, check_vector, check_weight, top_k

SCHEMA_VERSION = 1
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS nodes (
  id TEXT NOT NULL, version INTEGER NOT NULL, kind TEXT NOT NULL, label TEXT NOT NULL,
  text TEXT NOT NULL DEFAULT '', lang TEXT NOT NULL DEFAULT 'und',
  attrs TEXT NOT NULL DEFAULT '{}', valid_from INTEGER NOT NULL, valid_to INTEGER,
  PRIMARY KEY (id, version));
CREATE UNIQUE INDEX IF NOT EXISTS nodes_current ON nodes(id) WHERE valid_to IS NULL;
CREATE INDEX IF NOT EXISTS nodes_kind ON nodes(kind) WHERE valid_to IS NULL;
CREATE TABLE IF NOT EXISTS vectors (node_id TEXT PRIMARY KEY, dim INTEGER NOT NULL,
  vec BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS edges (
  id TEXT PRIMARY KEY, src TEXT NOT NULL, dst TEXT NOT NULL, relation TEXT NOT NULL,
  weight REAL NOT NULL CHECK (weight > 0 AND weight <= 1), attrs TEXT NOT NULL DEFAULT '{}',
  valid_from INTEGER NOT NULL, valid_to INTEGER);
CREATE INDEX IF NOT EXISTS edges_src ON edges(src) WHERE valid_to IS NULL;
CREATE INDEX IF NOT EXISTS edges_dst ON edges(dst) WHERE valid_to IS NULL;
CREATE TABLE IF NOT EXISTS episodes (
  id TEXT PRIMARY KEY, role TEXT NOT NULL, content TEXT NOT NULL, task_id TEXT,
  occurred_at INTEGER NOT NULL, mentions TEXT NOT NULL DEFAULT '[]',
  attrs TEXT NOT NULL DEFAULT '{}');
CREATE INDEX IF NOT EXISTS episodes_time ON episodes(occurred_at, id);
CREATE INDEX IF NOT EXISTS episodes_task ON episodes(task_id, occurred_at);
CREATE TABLE IF NOT EXISTS access_log (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, node_id TEXT NOT NULL, at INTEGER NOT NULL,
  reason TEXT NOT NULL, task_id TEXT);
CREATE INDEX IF NOT EXISTS access_node ON access_log(node_id, seq);
CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
  id UNINDEXED, body, tokenize = 'unicode61 remove_diacritics 0');
CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
  id UNINDEXED, body, tokenize = 'unicode61 remove_diacritics 0');
"""

_NODE_COLS = "id, version, kind, label, text, lang, attrs, valid_from, valid_to"
_EDGE_COLS = "id, src, dst, relation, weight, attrs, valid_from, valid_to"
_EP_COLS = "id, role, content, task_id, occurred_at, mentions, attrs"


def to_us(dt: datetime) -> int:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    delta = dt.astimezone(UTC) - _EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def from_us(us: int | None) -> datetime | None:
    return None if us is None else _EPOCH + timedelta(microseconds=us)


def _attrs(raw: str) -> dict[str, Any]:
    return {} if raw == "{}" else json.loads(raw)


def _json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def _fts_query(text: str) -> str | None:
    toks = sorted(set(tokens(text)))
    if not toks:
        return None
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in toks)


def _node_body(label: str, text: str, extra: str = "") -> str:
    return fold(f"{label} {label} {extra} {text}" if extra else f"{label} {label} {text}")


class SQLiteLTM:
    def __init__(
        self,
        path: str | os.PathLike[str],
        embedder_id: str,
        clock: Clock = utcnow,
        *,
        text_rank: str = "tfidf",
        bm25_k1: float = textrank.DEFAULT_K1,
        bm25_b: float = textrank.DEFAULT_B,
    ) -> None:
        textrank.check_text_rank(text_rank, bm25_k1, bm25_b)
        self.text_rank, self.bm25_k1, self.bm25_b = text_rank, bm25_k1, bm25_b
        self._clock = clock
        self._db = sqlite3.connect(str(path), isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(SCHEMA)
        meta = dict(self._db.execute("SELECT key, value FROM meta").fetchall())
        version = int(meta.get("schema_version", SCHEMA_VERSION))
        if version > SCHEMA_VERSION:
            self._db.close()
            raise ConfigError(f"schema_version {version} is newer than {SCHEMA_VERSION}")
        stored = meta.get("embedder_id")
        if stored is not None and stored != embedder_id:
            self._db.close()
            raise EmbedderMismatch(f"file was written with {stored!r}, not {embedder_id!r}")
        with self._tx():
            self._db.execute(
                "INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),)
            )
            self._db.execute("INSERT OR IGNORE INTO meta VALUES ('embedder_id', ?)", (embedder_id,))
        self.embedder_id = embedder_id
        dim = meta.get("dim")
        self._dim: int | None = None if dim is None else int(dim)
        # Read caches. This object is the only writer it knows of (as for `_matrix`),
        # so every write below keeps them in step; a second writer process is unsupported.
        self._matrix: tuple[list[str], np.ndarray] | None = None
        self._masks: dict[frozenset[str] | None, np.ndarray] = {}
        self._kind_of: dict[str, str] | None = None
        self._node_cache: dict[str, Node] = {}
        self._adj: dict[str, list[Edge]] = {}
        # bm25 only: per kind (node count, summed doc length in tokens); None = stale
        self._text_stats: dict[str, tuple[int, int]] | None = None

    # ------------------------------------------------------------ plumbing
    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield self._db
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    def _now(self) -> int:
        return to_us(self._clock())

    def _exists(self, node_id: str) -> bool:
        row = self._db.execute(
            "SELECT 1 FROM nodes WHERE id = ? AND valid_to IS NULL", (node_id,)
        ).fetchone()
        return row is not None

    @staticmethod
    def _node(row: tuple) -> Node:
        nid, version, kind, label, text, lang, attrs, vf, vt = row
        return Node(
            nid, NodeKind(kind), label, text, lang, _attrs(attrs), version,
            from_us(vf), from_us(vt),
        )  # fmt: skip

    @staticmethod
    def _edge(row: tuple) -> Edge:
        eid, src, dst, rel, w, attrs, vf, vt = row
        return Edge(eid, src, dst, rel, w, _attrs(attrs), from_us(vf), from_us(vt))

    @staticmethod
    def _episode(row: tuple) -> Episode:
        eid, role, content, task_id, at, mentions, attrs = row
        return Episode(
            eid, role, content, task_id, from_us(at), tuple(json.loads(mentions)),
            _attrs(attrs),
        )  # fmt: skip

    def _put_vector(self, node_id: str, v: np.ndarray) -> None:
        if self._dim is None:
            self._dim = int(v.shape[0])
            self._db.execute("INSERT OR REPLACE INTO meta VALUES ('dim', ?)", (str(self._dim),))
        self._db.execute(
            "INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)",
            (node_id, int(v.shape[0]), v.astype("<f4").tobytes()),
        )
        self._matrix = None
        self._masks = {}

    # ---------------------------------------------------------------- nodes
    def add_node(self, node: Node, vector: Vector | None = None, index_extra: str = "") -> Node:
        v = None if vector is None else check_vector(vector, self._dim)
        now = self._now()
        with self._tx() as db:
            if db.execute("SELECT 1 FROM nodes WHERE id = ?", (node.id,)).fetchone():
                raise DuplicateId(node.id)
            db.execute(
                f"INSERT INTO nodes ({_NODE_COLS}) VALUES (?, 1, ?, ?, ?, ?, ?, ?, NULL)",
                (node.id, NodeKind(node.kind).value, node.label, node.text, node.lang,
                 _json(node.attrs), now),
            )  # fmt: skip
            db.execute(
                "INSERT INTO nodes_fts (id, body) VALUES (?, ?)",
                (node.id, _node_body(node.label, node.text, index_extra)),
            )
            if v is not None:
                self._put_vector(node.id, v)
        if self._kind_of is not None:
            self._kind_of[node.id] = NodeKind(node.kind).value
        self._text_stats = None
        return self.get_node(node.id)

    def get_node(self, node_id: str, as_of: datetime | None = None) -> Node | None:
        if as_of is None:
            hit = self._node_cache.get(node_id)
            if hit is not None:
                return hit
            row = self._db.execute(
                f"SELECT {_NODE_COLS} FROM nodes WHERE id = ? AND valid_to IS NULL", (node_id,)
            ).fetchone()
            if row is None:
                return None
            node = self._node_cache[node_id] = self._node(row)
            return node
        else:
            t = to_us(as_of)
            row = self._db.execute(
                f"SELECT {_NODE_COLS} FROM nodes WHERE id = ? AND valid_from <= ? "
                "AND (valid_to IS NULL OR ? < valid_to) ORDER BY version DESC LIMIT 1",
                (node_id, t, t),
            ).fetchone()
        return None if row is None else self._node(row)

    def get_nodes(self, node_ids: Iterable[str]) -> list[Node]:
        ids = list(node_ids)
        if not ids:
            return []
        found = {i: self._node_cache[i] for i in ids if i in self._node_cache}
        missing = sorted({i for i in ids if i not in found})
        for i in range(0, len(missing), 500):
            chunk = missing[i : i + 500]
            marks = ",".join("?" * len(chunk))
            for row in self._db.execute(
                f"SELECT {_NODE_COLS} FROM nodes WHERE valid_to IS NULL AND id IN ({marks})",
                chunk,
            ):
                found[row[0]] = self._node_cache[row[0]] = self._node(row)
        return [found[i] for i in ids if i in found]

    def update_node(
        self,
        node_id: str,
        *,
        label: str | None = None,
        text: str | None = None,
        attrs: dict[str, Any] | None = None,
        vector: Vector | None = None,
    ) -> Node:
        v = None if vector is None else check_vector(vector, self._dim)
        now = self._now()
        with self._tx() as db:
            cur = self.get_node(node_id)
            if cur is None:
                raise NotFound(node_id)
            new_label = cur.label if label is None else label
            new_text = cur.text if text is None else text
            new_attrs = cur.attrs if attrs is None else attrs
            self._node_cache.pop(node_id, None)
            db.execute(
                "UPDATE nodes SET valid_to = ? WHERE id = ? AND valid_to IS NULL", (now, node_id)
            )
            db.execute(
                f"INSERT INTO nodes ({_NODE_COLS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                (node_id, cur.version + 1, NodeKind(cur.kind).value, new_label, new_text,
                 cur.lang, _json(new_attrs), now),
            )  # fmt: skip
            db.execute("DELETE FROM nodes_fts WHERE id = ?", (node_id,))
            db.execute(
                "INSERT INTO nodes_fts (id, body) VALUES (?, ?)",
                (node_id, _node_body(new_label, new_text)),
            )
            if v is not None:
                self._put_vector(node_id, v)
        self._text_stats = None
        return self.get_node(node_id)

    def node_history(self, node_id: str) -> list[Node]:
        rows = self._db.execute(
            f"SELECT {_NODE_COLS} FROM nodes WHERE id = ? ORDER BY version", (node_id,)
        ).fetchall()
        return [self._node(r) for r in rows]

    def node_ids(self, kinds: Iterable[NodeKind] | None = None) -> list[str]:
        if kinds is None:
            rows = self._db.execute(
                "SELECT id FROM nodes WHERE valid_to IS NULL ORDER BY id"
            ).fetchall()
        else:
            ks = [NodeKind(k).value for k in kinds]
            if not ks:
                return []
            marks = ",".join("?" * len(ks))
            rows = self._db.execute(
                f"SELECT id FROM nodes WHERE valid_to IS NULL AND kind IN ({marks}) ORDER BY id",
                ks,
            ).fetchall()
        return [r[0] for r in rows]

    def count_nodes(self) -> int:
        return self._db.execute("SELECT count(*) FROM nodes WHERE valid_to IS NULL").fetchone()[0]

    # ---------------------------------------------------------------- edges
    def add_edge(self, edge: Edge) -> Edge:
        check_weight(edge.weight)
        now = self._now()
        with self._tx() as db:
            if db.execute("SELECT 1 FROM edges WHERE id = ?", (edge.id,)).fetchone():
                raise DuplicateId(edge.id)
            for end in (edge.src, edge.dst):
                if not self._exists(end):
                    raise NotFound(end)
            db.execute(
                f"INSERT INTO edges ({_EDGE_COLS}) VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
                (edge.id, edge.src, edge.dst, edge.relation, float(edge.weight),
                 _json(edge.attrs), now),
            )  # fmt: skip
        row = self._db.execute(f"SELECT {_EDGE_COLS} FROM edges WHERE id = ?", (edge.id,))
        stored = self._edge(row.fetchone())
        for end in {stored.src, stored.dst}:
            if end in self._adj:
                insort(self._adj[end], stored, key=lambda e: e.id)
        return stored

    def close_edge(self, edge_id: str) -> None:
        now = self._now()
        with self._tx() as db:
            ends = db.execute("SELECT src, dst FROM edges WHERE id = ?", (edge_id,)).fetchone()
            if not ends:
                raise NotFound(edge_id)
            db.execute(
                "UPDATE edges SET valid_to = ? WHERE id = ? AND valid_to IS NULL", (now, edge_id)
            )
        for end in set(ends):
            if end in self._adj:
                self._adj[end] = [e for e in self._adj[end] if e.id != edge_id]

    def _edges_dir(self, column: str, node_id: str) -> list[tuple]:
        # one indexed lookup per direction; "src = ? OR dst = ?" defeats the partial indexes
        return self._db.execute(
            f"SELECT {_EDGE_COLS} FROM edges WHERE {column} = ? AND valid_to IS NULL",
            (node_id,),
        ).fetchall()

    def edges_of(self, node_id: str, direction: str = "both") -> list[Edge]:
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}")
        edges = self._adj.get(node_id)
        if edges is None:
            rows: dict[str, tuple] = {}
            rows.update((r[0], r) for r in self._edges_dir("src", node_id))
            rows.update((r[0], r) for r in self._edges_dir("dst", node_id))
            edges = self._adj[node_id] = [self._edge(rows[i]) for i in sorted(rows)]
        if direction == "out":
            return [e for e in edges if e.src == node_id]
        if direction == "in":
            return [e for e in edges if e.dst == node_id]
        return list(edges)

    def degree(self, node_id: str) -> int:
        if node_id not in self._adj:
            self.edges_of(node_id)
        return len(self._adj[node_id])

    # ------------------------------------------------------ vectors, search
    def get_vector(self, node_id: str) -> Vector | None:
        if self._matrix is not None:
            ids, mat = self._matrix
            n = _index_of(ids, node_id)
            if n is not None:
                return mat[n].copy()
        row = self._db.execute("SELECT vec FROM vectors WHERE node_id = ?", (node_id,)).fetchone()
        return None if row is None else np.frombuffer(row[0], dtype="<f4").astype(np.float32)

    def _vectors(self) -> tuple[list[str], np.ndarray]:
        if self._matrix is None:
            rows = self._db.execute(
                "SELECT v.node_id, v.vec FROM vectors v JOIN nodes n "
                "ON n.id = v.node_id AND n.valid_to IS NULL ORDER BY v.node_id"
            ).fetchall()
            ids = [r[0] for r in rows]
            mat = (
                np.stack([np.frombuffer(r[1], dtype="<f4") for r in rows]).astype(np.float32)
                if rows
                else np.zeros((0, self._dim or 0), dtype=np.float32)
            )
            self._matrix = (ids, mat)
        return self._matrix

    def knn(
        self,
        vector: Vector,
        k: int,
        kinds: Iterable[NodeKind] | None = None,
        exclude: Iterable[str] = (),
    ) -> list[ScoredId]:
        ids, mat = self._vectors()
        if k <= 0 or not ids:
            return []
        q = check_vector(vector, self._dim)
        key = self._kind_key(kinds)
        if key not in self._masks:
            kind_of = self._kinds()
            self._masks[key] = np.array(
                [key is None or kind_of.get(i) in key for i in ids], dtype=bool
            )
        mask = self._masks[key]
        skip = [n for i in set(exclude) if (n := _index_of(ids, i)) is not None]
        if skip:
            mask = mask.copy()
            mask[skip] = False
        return top_k(ids, mat @ q, np.flatnonzero(mask), k)

    def _kinds(self) -> dict[str, str]:
        if self._kind_of is None:
            self._kind_of = dict(
                self._db.execute("SELECT id, kind FROM nodes WHERE valid_to IS NULL").fetchall()
            )
        return self._kind_of

    @staticmethod
    def _kind_key(kinds: Iterable[NodeKind] | None) -> frozenset[str] | None:
        return None if kinds is None else frozenset(NodeKind(k).value for k in kinds)

    def _fts(self, table: str, query: str, k: int) -> list[ScoredId]:
        q = _fts_query(query)
        if k <= 0 or q is None:
            return []
        rows = self._db.execute(
            f"SELECT id, -bm25({table}) FROM {table} WHERE {table} MATCH ?", (q,)
        ).fetchall()
        hits = [ScoredId(i, float(s)) for i, s in rows if s > 0]
        hits.sort(key=lambda h: (-h.score, h.id))
        return hits

    def text_search(
        self, query: str, k: int, kinds: Iterable[NodeKind] | None = None
    ) -> list[ScoredId]:
        key = self._kind_key(kinds)
        if self.text_rank == "bm25":
            return self._bm25(query, k, key)
        hits = self._fts("nodes_fts", query, k)
        if key is not None:
            kind_of = self._kinds()
            hits = [h for h in hits if kind_of.get(h.id) in key]
        return hits[: max(k, 0)]

    def _bm25(self, query: str, k: int, key: frozenset[str] | None) -> list[ScoredId]:
        """Okapi BM25 (archive.ltm.textrank) like InMemoryLTM. FTS5 only selects the
        candidate rows; term counts come from re-tokenising their stored body with
        archive.casefold.tokens, so the numbers match the in-memory store whenever FTS5
        and that tokenizer agree on word boundaries (plain words; `_` and similar differ)."""
        q = set(tokens(query))
        match = _fts_query(query)
        if k <= 0 or not q or match is None:
            return []
        kind_of = self._kinds()
        if self._text_stats is None:
            stats: dict[str, list[int]] = {}
            for nid, body in self._db.execute("SELECT id, body FROM nodes_fts"):
                kd = kind_of.get(nid)
                if kd is None:
                    continue
                st = stats.setdefault(kd, [0, 0])
                st[0] += 1
                st[1] += len(tokens(body)) or 1
            self._text_stats = {kd: (a, b) for kd, (a, b) in stats.items()}
        kinds = self._text_stats if key is None else {x: v for x, v in self._text_stats.items() if x in key}
        n = sum(v[0] for v in kinds.values())
        avgdl = (sum(v[1] for v in kinds.values()) / n) if n else 1.0
        docs: dict[str, tuple[Counter[str], int]] = {}
        df: Counter[str] = Counter()
        for nid, body in self._db.execute(
            "SELECT id, body FROM nodes_fts WHERE nodes_fts MATCH ?", (match,)
        ):
            if key is not None and kind_of.get(nid) not in key:
                continue
            toks = tokens(body)
            c = Counter(toks)
            docs[nid] = (c, len(toks) or 1)
            for t in q:
                if t in c:
                    df[t] += 1
        idf = {t: textrank.idf(n, df[t]) for t in df}
        hits = []
        for nid, (c, dl) in docs.items():
            s = sum(
                textrank.term_score(c[t], dl, avgdl, idf[t], self.bm25_k1, self.bm25_b)
                for t in q
                if t in c
            )
            if s > 0:
                hits.append(ScoredId(nid, s))
        hits.sort(key=lambda h: (-h.score, h.id))
        return hits[: max(k, 0)]

    # ---------------------------------------------------- episodes, access
    def add_episode(self, episode: Episode) -> Episode:
        at = to_us(episode.occurred_at) if episode.occurred_at else self._now()
        with self._tx() as db:
            if db.execute("SELECT 1 FROM episodes WHERE id = ?", (episode.id,)).fetchone():
                raise DuplicateId(episode.id)
            db.execute(
                f"INSERT INTO episodes ({_EP_COLS}) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (episode.id, episode.role, episode.content, episode.task_id, at,
                 _json(list(episode.mentions)), _json(episode.attrs)),
            )  # fmt: skip
            db.execute(
                "INSERT INTO episodes_fts (id, body) VALUES (?, ?)",
                (episode.id, fold(episode.content)),
            )
        return self.get_episode(episode.id)

    def episodes(
        self,
        task_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = None,
    ) -> list[Episode]:
        if limit is not None and limit <= 0:
            return []
        where, params = [], []
        if task_id is not None:
            where.append("task_id = ?")
            params.append(task_id)
        if since is not None:
            where.append("occurred_at >= ?")
            params.append(to_us(since))
        if until is not None:
            where.append("occurred_at < ?")
            params.append(to_us(until))
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        sql = f"SELECT {_EP_COLS} FROM episodes {clause} ORDER BY occurred_at DESC, id DESC"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        rows = self._db.execute(sql, params).fetchall()
        return [self._episode(r) for r in reversed(rows)]

    def get_episode(self, episode_id: str) -> Episode | None:
        row = self._db.execute(
            f"SELECT {_EP_COLS} FROM episodes WHERE id = ?", (episode_id,)
        ).fetchone()
        return None if row is None else self._episode(row)

    def episode_search(self, query: str, k: int) -> list[ScoredId]:
        return self._fts("episodes_fts", query, k)[: max(k, 0)]

    def log_access(
        self, node_ids: Iterable[str], reason: AccessReason, task_id: str | None = None
    ) -> None:
        ids = list(node_ids)
        reason = AccessReason(reason)
        now = self._now()
        with self._tx() as db:
            for i in ids:
                if not db.execute("SELECT 1 FROM nodes WHERE id = ?", (i,)).fetchone():
                    raise NotFound(i)
            db.executemany(
                "INSERT INTO access_log (node_id, at, reason, task_id) VALUES (?, ?, ?, ?)",
                [(i, now, reason.value, task_id) for i in ids],
            )

    def access_history(self, node_id: str) -> list[AccessEvent]:
        rows = self._db.execute(
            "SELECT node_id, at, reason, task_id FROM access_log WHERE node_id = ? ORDER BY seq",
            (node_id,),
        ).fetchall()
        return [AccessEvent(n, from_us(at), AccessReason(r), t) for n, at, r, t in rows]

    def close(self) -> None:
        self._db.close()
