"""SQLiteLTM: persistent long-term memory in one SQLite file.

Layout and behaviour: context/DATA_MODEL.md. Semantics match the reference
InMemoryLTM; tests/contract/test_ltm_contract.py runs against both.
Nothing is overwritten or deleted (R4): node updates add versions, edges
are closed, episodes and access events are append-only. The one exception is the explicit
user forget (`purge_nodes`, `purge_user`, `rewrite_node`): it removes rows for good.

vB4.1: one connection shared by every thread (check_same_thread=False) behind one RLock; a write
is one transaction (`tx()`, re-entrant: inner calls are savepoints); a change counter in `meta`
('gen') lets a second process's commits be noticed cheaply; rows carry a `user`, and a store
object is a view of one user (`view_for`).
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import threading
import weakref
from collections import Counter
from bisect import insort
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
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
from archive.errors import ConfigError, DuplicateId, EmbedderMismatch, LockTimeout, NotFound
from archive.ltm.memory_store import SEP, DIRECTIONS, _index_of, check_id, check_vector, check_weight, top_k

SCHEMA_VERSION = 2  # 1: vB3.AIO files; 2: vB4.1 (user column, node_dates, change counter)
MAX_SCHEMA_VERSION = 3  # 3: vB4.2 file tables, written only when the first file is added (archive/files/store.py)
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

# Statements for a new file (schema 2). Old files get the same objects through `_upgrade`.
TABLES = [
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    """CREATE TABLE IF NOT EXISTS nodes (
  id TEXT NOT NULL, version INTEGER NOT NULL, kind TEXT NOT NULL, label TEXT NOT NULL,
  text TEXT NOT NULL DEFAULT '', lang TEXT NOT NULL DEFAULT 'und',
  attrs TEXT NOT NULL DEFAULT '{}', valid_from INTEGER NOT NULL, valid_to INTEGER,
  user TEXT NOT NULL DEFAULT '', PRIMARY KEY (id, version))""",
    "CREATE UNIQUE INDEX IF NOT EXISTS nodes_current ON nodes(id) WHERE valid_to IS NULL",
    "CREATE INDEX IF NOT EXISTS nodes_kind ON nodes(kind) WHERE valid_to IS NULL",
    """CREATE TABLE IF NOT EXISTS vectors (node_id TEXT PRIMARY KEY, dim INTEGER NOT NULL,
  vec BLOB NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS edges (
  id TEXT PRIMARY KEY, src TEXT NOT NULL, dst TEXT NOT NULL, relation TEXT NOT NULL,
  weight REAL NOT NULL CHECK (weight > 0 AND weight <= 1), attrs TEXT NOT NULL DEFAULT '{}',
  valid_from INTEGER NOT NULL, valid_to INTEGER)""",
    "CREATE INDEX IF NOT EXISTS edges_src ON edges(src) WHERE valid_to IS NULL",
    "CREATE INDEX IF NOT EXISTS edges_dst ON edges(dst) WHERE valid_to IS NULL",
    """CREATE TABLE IF NOT EXISTS episodes (
  id TEXT PRIMARY KEY, role TEXT NOT NULL, content TEXT NOT NULL, task_id TEXT,
  occurred_at INTEGER NOT NULL, mentions TEXT NOT NULL DEFAULT '[]',
  attrs TEXT NOT NULL DEFAULT '{}', user TEXT NOT NULL DEFAULT '')""",
    "CREATE INDEX IF NOT EXISTS episodes_time ON episodes(occurred_at, id)",
    "CREATE INDEX IF NOT EXISTS episodes_task ON episodes(task_id, occurred_at)",
    """CREATE TABLE IF NOT EXISTS access_log (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, node_id TEXT NOT NULL, at INTEGER NOT NULL,
  reason TEXT NOT NULL, task_id TEXT)""",
    "CREATE INDEX IF NOT EXISTS access_node ON access_log(node_id, seq)",
    """CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
  id UNINDEXED, body, tokenize = 'unicode61 remove_diacritics 0')""",
    """CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
  id UNINDEXED, body, tokenize = 'unicode61 remove_diacritics 0')""",
    # resolved relative dates of a node version (text = None: the text has no date to resolve)
    """CREATE TABLE IF NOT EXISTS node_dates (
  id TEXT PRIMARY KEY, version INTEGER NOT NULL, text TEXT)""",
]
INDEXES_V2 = [
    "CREATE INDEX IF NOT EXISTS nodes_user ON nodes(user, kind) WHERE valid_to IS NULL",
    "CREATE INDEX IF NOT EXISTS episodes_user ON episodes(user)",
]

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


_UNSET = object()
_check_id = check_id


COUNTED_MAX = 50_000  # nodes whose term counts a view keeps in RAM


class _Core:
    """What every user view of one file shares: connection, lock, transaction depth."""

    def __init__(self, path: str, busy_s: float) -> None:
        self.path = path
        self.busy_s = busy_s
        self.db = sqlite3.connect(path, isolation_level=None, check_same_thread=False, timeout=busy_s)
        self.db.execute(f"PRAGMA busy_timeout={int(busy_s * 1000)}")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA secure_delete=ON")  # freed bytes are overwritten with zeros
        self.owner: int | None = None  # thread that is inside an operation (it holds the lock)
        self.short_wait = 0.0  # > 0: the next write transaction waits only this long (read-time logging)
        self.busy_now = busy_s  # what busy_timeout is set to on the connection right now
        self.lock = threading.RLock()
        self.wdepth = 0  # write transaction depth (1 = outermost)
        self.odepth = 0  # nested operations (reads and writes)
        self.snapshot = False  # a read snapshot is open (writes are buffered)
        self.dirty = False
        self.scrub = False  # words were deleted: merge the text indexes before COMMIT
        self.epoch = 0  # bumped by every committed content change of this process
        self.refs = 0
        self.views: weakref.WeakSet[SQLiteLTM] = weakref.WeakSet()
        self.pending_access: list[tuple[list[str], str, str | None, int]] = []
        self.pending_dates: list[tuple[str, int, str | None]] = []

    def set_busy(self, seconds: float) -> None:
        if seconds != self.busy_now:
            self.db.execute(f"PRAGMA busy_timeout={int(seconds * 1000)}")
            self.busy_now = seconds

    def acquire(self) -> None:
        if not self.lock.acquire(timeout=self.busy_s):
            raise LockTimeout(
                f"another thread has used {self.path} for more than {self.busy_s:g} s "
                "(lock_timeout); try again or raise lock_timeout"
            )

    def release(self) -> None:
        self.lock.release()

    def lock_error(self, exc: sqlite3.OperationalError) -> Exception:
        if "locked" in str(exc) or "busy" in str(exc):
            return LockTimeout(
                f"{self.path} is locked by another process for more than {self.busy_s:g} s "
                "(lock_timeout); try again or raise lock_timeout"
            )
        return exc

    def reset_views(self) -> None:
        for v in list(self.views):
            v._reset_caches()

    @contextmanager
    def write(self, view: SQLiteLTM) -> Iterator[sqlite3.Connection]:
        """Outermost call: BEGIN IMMEDIATE ... COMMIT; inner calls: a savepoint each."""
        self.acquire()
        try:
            db = self.db
            if self.wdepth == 0:
                if self.snapshot:
                    raise ConfigError("internal: write inside a read snapshot")
                try:
                    if self.short_wait:
                        self.set_busy(self.short_wait)
                    else:
                        self.set_busy(self.busy_s)
                    db.execute("BEGIN IMMEDIATE")
                except sqlite3.OperationalError as exc:
                    raise self.lock_error(exc) from exc
                self.wdepth, self.dirty, self.scrub = 1, False, False
                try:
                    view._sync()
                    yield db
                except BaseException:
                    self.wdepth = 0
                    self._rollback()
                    raise
                try:
                    gen = None
                    if self.scrub:
                        self._merge_text_indexes()
                    if self.dirty:
                        db.execute("UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'gen'")
                        gen = int(db.execute("SELECT value FROM meta WHERE key = 'gen'").fetchone()[0])
                    db.execute("COMMIT")
                except BaseException:
                    self.wdepth = 0
                    self._rollback()
                    raise
                self.wdepth = 0
                if self.dirty:
                    self.epoch += 1
                    view.seen_epoch, view.seen_gen = self.epoch, gen
            else:
                sp = f"sp{self.wdepth}"
                db.execute(f"SAVEPOINT {sp}")
                self.wdepth += 1
                try:
                    yield db
                except BaseException:
                    self.wdepth -= 1
                    db.execute(f"ROLLBACK TO {sp}")
                    db.execute(f"RELEASE {sp}")
                    self.reset_views()
                    raise
                self.wdepth -= 1
                db.execute(f"RELEASE {sp}")
        finally:
            self.release()

    def _merge_text_indexes(self) -> None:
        """Merge the text indexes so deleted words leave their segments (secure_delete then
        zeroes the freed pages)."""
        for t in ("nodes_fts", "episodes_fts"):
            self.db.execute(f"INSERT INTO {t}({t}) VALUES ('optimize')")

    def _rollback(self) -> None:
        try:
            self.db.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        self.pending_access.clear()
        self.pending_dates.clear()
        self.reset_views()


class _Null:
    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> bool:
        return False


_NULL = _Null()


class _Op:
    """Context manager of `SQLiteLTM.op` (a class, not a generator: it runs for every store call)."""

    __slots__ = ("v", "snap", "outer", "began", "ok")

    def __init__(self, view: SQLiteLTM, snapshot: bool) -> None:
        self.v, self.snap, self.began, self.ok = view, snapshot, False, False
        self.outer = False

    def __enter__(self) -> None:
        c = self.v.core
        c.acquire()
        self.outer = c.odepth == 0
        if self.outer:
            c.owner = threading.get_ident()
        c.odepth += 1
        if self.outer and c.wdepth == 0:
            try:
                if self.snap:
                    try:
                        c.db.execute("BEGIN")
                    except sqlite3.OperationalError as exc:
                        raise c.lock_error(exc) from exc
                    self.began, c.snapshot = True, True
                self.v._sync()
            except BaseException:
                self.__exit__(*sys.exc_info())
                raise

    def __exit__(self, et, ev, tb) -> bool:
        c = self.v.core
        c.odepth -= 1
        try:
            if self.began:
                c.snapshot = False
                try:
                    c.db.execute("COMMIT")
                finally:
                    if et is None:
                        self.v._flush_pending()
                    else:
                        c.pending_access.clear()
                        c.pending_dates.clear()
        finally:
            if c.odepth == 0:
                c.owner = None
            c.release()
        return False


class SQLiteLTM:
    def __init__(
        self,
        path: str | os.PathLike[str] | None,
        embedder_id: str,
        clock: Clock = utcnow,
        *,
        text_rank: str = "tfidf",
        bm25_k1: float = textrank.DEFAULT_K1,
        bm25_b: float = textrank.DEFAULT_B,
        user: str = "",
        lock_timeout: float = 10.0,
        hooks: tuple | None = None,
        _core: _Core | None = None,
    ) -> None:
        """`user`: the view's user ("" = the single-user behaviour of earlier versions).
        `lock_timeout`: seconds to wait for the file lock or the in-process lock before
        LockTimeout. `hooks`: (is_current(db) -> bool, migrate(db)) of a layer that keeps its own
        tables in the file; migrate runs in the same transaction as the schema upgrade."""
        textrank.check_text_rank(text_rank, bm25_k1, bm25_b)
        self.text_rank, self.bm25_k1, self.bm25_b = text_rank, bm25_k1, bm25_b
        self._clock = clock
        self.user = user
        self.ns = False  # True when a UserStore prefixes the ids (they then contain the separator)
        self.embedder_id = embedder_id
        self.lock_timeout = lock_timeout
        self.hooks = hooks
        self.seen_epoch, self.seen_gen = -1, -1
        if _core is None:
            _core = _Core(str(path), lock_timeout)
            try:
                self.core = _core
                self._prepare(embedder_id)
            except BaseException:
                _core.db.close()
                raise
        self.core = _core
        _core.refs += 1
        _core.views.add(self)
        self._reset_caches()

    # ------------------------------------------------------------ plumbing
    @property
    def _db(self) -> sqlite3.Connection:
        return self.core.db

    def _prepare(self, embedder_id: str) -> None:
        """Check embedder and schema version; create or upgrade the file in ONE transaction."""
        db = self.core.db
        has_meta = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
        ).fetchone()
        meta = dict(db.execute("SELECT key, value FROM meta").fetchall()) if has_meta else {}
        self._check_meta(meta, embedder_id)
        if meta.get("schema_version") in (str(SCHEMA_VERSION), str(MAX_SCHEMA_VERSION)) and (
            self.hooks is None or self.hooks[0](db)
        ):
            return
        with self.core.write(self):
            for stmt in TABLES:
                db.execute(stmt)
            meta = dict(db.execute("SELECT key, value FROM meta").fetchall())
            self._check_meta(meta, embedder_id)
            if int(meta.get("schema_version", SCHEMA_VERSION)) < 2:
                self._upgrade_v1(db)
            for stmt in INDEXES_V2:
                db.execute(stmt)
            if self.hooks is not None:
                self.hooks[1](db)
            for k, v in (("schema_version", str(SCHEMA_VERSION)), ("gen", "0")):
                db.execute("INSERT OR IGNORE INTO meta VALUES (?, ?)", (k, v))
            db.execute("UPDATE meta SET value = ? WHERE key = 'schema_version' AND CAST(value AS INTEGER) < ?",
                       (str(SCHEMA_VERSION), SCHEMA_VERSION))
            db.execute("INSERT OR IGNORE INTO meta VALUES ('embedder_id', ?)", (embedder_id,))
            self.core.dirty = True

    @staticmethod
    def _upgrade_v1(db: sqlite3.Connection) -> None:
        for table in ("nodes", "episodes"):
            cols = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
            if "user" not in cols:
                db.execute(f"ALTER TABLE {table} ADD COLUMN user TEXT NOT NULL DEFAULT ''")

    @staticmethod
    def _check_meta(meta: dict[str, str], embedder_id: str) -> None:
        version = int(meta.get("schema_version", 1))
        if version > MAX_SCHEMA_VERSION:
            raise ConfigError(f"schema_version {version} is newer than {MAX_SCHEMA_VERSION}")
        stored = meta.get("embedder_id")
        if stored is not None and stored != embedder_id:
            raise EmbedderMismatch(f"file was written with {stored!r}, not {embedder_id!r}")

    @property
    def db(self) -> sqlite3.Connection:
        """The shared connection (for layers that keep their own tables; use inside `tx()`)."""
        return self.core.db

    def view_for(self, user: str):
        """Another user's view of the same file: same connection, own caches. For a user other
        than "" the view keeps its ids in a space of their own (two users can both have "s1")."""
        raw = SQLiteLTM(
            None, self.embedder_id, self._clock, text_rank=self.text_rank, bm25_k1=self.bm25_k1,
            bm25_b=self.bm25_b, user=user, lock_timeout=self.lock_timeout, hooks=self.hooks,
            _core=self.core,
        )
        return raw if user == "" else UserStore(raw)

    def _reset_caches(self) -> None:
        self._matrix: tuple[list[str], np.ndarray] | None = None
        self._masks: dict[frozenset[str] | None, np.ndarray] = {}
        self._kind_of: dict[str, str] | None = None
        self._node_cache: dict[str, Node] = {}
        self._adj: dict[str, list[Edge]] = {}
        self._dates: dict[str, tuple[int, str | None]] = {}
        # bm25 only: per kind (node count, summed doc length in tokens); None = stale
        self._text_stats: dict[str, tuple[int, int]] | None = None
        self._counted: dict[str, tuple[Counter[str], int]] = {}  # term counts of indexed nodes
        self._df: dict[str, Counter[str]] | None = None  # per kind: nodes containing a term
        try:
            row = self.core.db.execute("SELECT value FROM meta WHERE key = 'dim'").fetchone()
            self._dim = None if row is None else int(row[0])
        except sqlite3.OperationalError:
            self._dim = None

    def _read_gen(self) -> int:
        try:
            row = self.core.db.execute("SELECT value FROM meta WHERE key = 'gen'").fetchone()
        except sqlite3.OperationalError:
            return 0
        return int(row[0]) if row else 0

    def _sync(self) -> None:
        """Drop the read caches when this process or another one changed the content."""
        gen = self._read_gen()
        if self.core.epoch != self.seen_epoch or gen != self.seen_gen:
            self._reset_caches()
            self.seen_epoch, self.seen_gen = self.core.epoch, gen

    def _fast(self):
        """`op()` unless this thread is already inside an operation (then nothing to do)."""
        return _NULL if self.core.owner == threading.get_ident() else _Op(self, False)

    def op(self, snapshot: bool = False) -> _Op:
        """One operation under the lock. Outermost: caches are synced; with `snapshot` the whole
        operation reads one committed state (a WAL read transaction) and its writes (access log,
        date cache) are buffered and written after it."""
        return _Op(self, snapshot)

    def tx(self):
        """All-or-nothing writes: `with store.tx(): ...` (re-entrant; inner blocks are savepoints)."""
        return self.core.write(self)

    def _touch(self) -> None:
        self.core.dirty = True

    def content_key(self) -> tuple[int, int]:
        """Changes whenever the content seen through this view may have changed."""
        return (self.seen_epoch, self.seen_gen)

    FLUSH_WAIT_S = 0.5  # a reader does not wait long for the write lock just to log its reads
    PENDING_CAP = 10_000

    def _flush_pending(self) -> None:
        """Write the access records and date-cache entries a read snapshot collected. Another
        process holding the write lock does not fail the read: they stay queued and are tried
        again after the next operation (lost only if the process ends first)."""
        c = self.core
        acc, dates = list(c.pending_access), list(c.pending_dates)
        c.pending_access.clear()
        c.pending_dates.clear()
        if not acc and not dates:
            return
        c.short_wait = self.FLUSH_WAIT_S
        try:
            with self.tx() as db:
                for ids, reason, task_id, now in acc:
                    db.executemany(
                        "INSERT INTO access_log (node_id, at, reason, task_id) VALUES (?, ?, ?, ?)",
                        [(i, now, reason, task_id) for i in ids],
                    )
                for nid, ver, text in dates:
                    db.execute("INSERT OR REPLACE INTO node_dates VALUES (?, ?, ?)", (nid, ver, text))
        except LockTimeout:
            c.pending_access[:0] = acc
            c.pending_dates[:0] = dates
            del c.pending_access[: max(0, len(c.pending_access) - self.PENDING_CAP)]
            del c.pending_dates[: max(0, len(c.pending_dates) - self.PENDING_CAP)]
        finally:
            c.short_wait = 0.0

    def _now(self) -> int:
        return to_us(self._clock())

    def _exists(self, node_id: str) -> bool:
        row = self._db.execute(
            "SELECT 1 FROM nodes WHERE id = ? AND valid_to IS NULL AND user = ?", (node_id, self.user)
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
        if not self.ns:
            _check_id(node.id)
        with self._fast():
            v = None if vector is None else check_vector(vector, self._dim)
            now = self._now()
            with self.tx() as db:
                if db.execute("SELECT 1 FROM nodes WHERE id = ?", (node.id,)).fetchone():
                    raise DuplicateId(node.id)
                db.execute(
                    f"INSERT INTO nodes ({_NODE_COLS}, user) VALUES (?, 1, ?, ?, ?, ?, ?, ?, NULL, ?)",
                    (node.id, NodeKind(node.kind).value, node.label, node.text, node.lang,
                     _json(node.attrs), now, self.user),
                )  # fmt: skip
                db.execute(
                    "INSERT INTO nodes_fts (id, body) VALUES (?, ?)",
                    (node.id, _node_body(node.label, node.text, index_extra)),
                )
                if v is not None:
                    self._put_vector(node.id, v)
                self._touch()
            if self._kind_of is not None:
                self._kind_of[node.id] = NodeKind(node.kind).value
            self._text_stats = self._df = None
            self._counted.pop(node.id, None)
            return self.get_node(node.id)

    def get_node(self, node_id: str, as_of: datetime | None = None) -> Node | None:
        with self._fast():
            if as_of is None:
                hit = self._node_cache.get(node_id)
                if hit is not None:
                    return hit
                row = self._db.execute(
                    f"SELECT {_NODE_COLS} FROM nodes WHERE id = ? AND valid_to IS NULL AND user = ?",
                    (node_id, self.user),
                ).fetchone()
                if row is None:
                    return None
                node = self._node_cache[node_id] = self._node(row)
                return node
            t = to_us(as_of)
            row = self._db.execute(
                f"SELECT {_NODE_COLS} FROM nodes WHERE id = ? AND user = ? AND valid_from <= ? "
                "AND (valid_to IS NULL OR ? < valid_to) ORDER BY version DESC LIMIT 1",
                (node_id, self.user, t, t),
            ).fetchone()
            return None if row is None else self._node(row)

    def get_nodes(self, node_ids: Iterable[str]) -> list[Node]:
        with self._fast():
            ids = list(node_ids)
            if not ids:
                return []
            found = {i: self._node_cache[i] for i in ids if i in self._node_cache}
            missing = sorted({i for i in ids if i not in found})
            for i in range(0, len(missing), 500):
                chunk = missing[i : i + 500]
                marks = ",".join("?" * len(chunk))
                for row in self._db.execute(
                    f"SELECT {_NODE_COLS} FROM nodes WHERE valid_to IS NULL AND user = ? "
                    f"AND id IN ({marks})",
                    [self.user, *chunk],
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
        with self._fast():
            v = None if vector is None else check_vector(vector, self._dim)
            now = self._now()
            with self.tx() as db:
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
                    f"INSERT INTO nodes ({_NODE_COLS}, user) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)",
                    (node_id, cur.version + 1, NodeKind(cur.kind).value, new_label, new_text,
                     cur.lang, _json(new_attrs), now, self.user),
                )  # fmt: skip
                db.execute("DELETE FROM nodes_fts WHERE id = ?", (node_id,))
                db.execute(
                    "INSERT INTO nodes_fts (id, body) VALUES (?, ?)",
                    (node_id, _node_body(new_label, new_text)),
                )
                if v is not None:
                    self._put_vector(node_id, v)
                self._touch()
            self._text_stats = self._df = None
            self._counted.pop(node_id, None)
            return self.get_node(node_id)

    def node_history(self, node_id: str) -> list[Node]:
        with self._fast():
            rows = self._db.execute(
                f"SELECT {_NODE_COLS} FROM nodes WHERE id = ? AND user = ? ORDER BY version",
                (node_id, self.user),
            ).fetchall()
            return [self._node(r) for r in rows]

    def node_ids(self, kinds: Iterable[NodeKind] | None = None) -> list[str]:
        with self._fast():
            if kinds is None:
                rows = self._db.execute(
                    "SELECT id FROM nodes WHERE valid_to IS NULL AND user = ? ORDER BY id", (self.user,)
                ).fetchall()
            else:
                ks = [NodeKind(k).value for k in kinds]
                if not ks:
                    return []
                marks = ",".join("?" * len(ks))
                rows = self._db.execute(
                    f"SELECT id FROM nodes WHERE valid_to IS NULL AND user = ? AND kind IN ({marks}) "
                    "ORDER BY id",
                    [self.user, *ks],
                ).fetchall()
            return [r[0] for r in rows]

    def count_nodes(self) -> int:
        with self._fast():
            return self._db.execute(
                "SELECT count(*) FROM nodes WHERE valid_to IS NULL AND user = ?", (self.user,)
            ).fetchone()[0]

    # ---------------------------------------------------------------- edges
    def add_edge(self, edge: Edge) -> Edge:
        if not self.ns:
            _check_id(edge.id)
        check_weight(edge.weight)
        with self._fast():
            now = self._now()
            with self.tx() as db:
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
                self._touch()
            row = self._db.execute(f"SELECT {_EDGE_COLS} FROM edges WHERE id = ?", (edge.id,))
            stored = self._edge(row.fetchone())
            for end in {stored.src, stored.dst}:
                if end in self._adj:
                    insort(self._adj[end], stored, key=lambda e: e.id)
            return stored

    def close_edge(self, edge_id: str) -> None:
        with self._fast():
            now = self._now()
            with self.tx() as db:
                ends = db.execute("SELECT src, dst FROM edges WHERE id = ?", (edge_id,)).fetchone()
                if not ends or not self._exists(ends[0]):
                    raise NotFound(edge_id)
                db.execute(
                    "UPDATE edges SET valid_to = ? WHERE id = ? AND valid_to IS NULL", (now, edge_id)
                )
                self._touch()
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
        with self._fast():
            edges = self._adj.get(node_id)
            if edges is None:
                if node_id not in self._kinds():  # not this user's node: it has no edges here
                    return []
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
        with self._fast():
            if node_id not in self._adj:
                self.edges_of(node_id)
            return len(self._adj.get(node_id, ()))

    # ------------------------------------------------------ vectors, search
    def get_vector(self, node_id: str) -> Vector | None:
        with self._fast():
            if self._matrix is not None:
                ids, mat = self._matrix
                n = _index_of(ids, node_id)
                if n is not None:
                    return mat[n].copy()
            row = self._db.execute(
                "SELECT v.vec FROM vectors v JOIN nodes n ON n.id = v.node_id "
                "AND n.valid_to IS NULL AND n.user = ? WHERE v.node_id = ?",
                (self.user, node_id),
            ).fetchone()
            return None if row is None else np.frombuffer(row[0], dtype="<f4").astype(np.float32)

    def _vectors(self) -> tuple[list[str], np.ndarray]:
        if self._matrix is None:
            rows = self._db.execute(
                "SELECT v.node_id, v.vec FROM vectors v CROSS JOIN nodes n "  # CROSS JOIN: vectors scan in id order
                "ON n.id = v.node_id AND n.valid_to IS NULL AND n.user = ? ORDER BY v.node_id",
                (self.user,),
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
        with self._fast():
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
                self._db.execute(
                    "SELECT id, kind FROM nodes WHERE valid_to IS NULL AND user = ?", (self.user,)
                ).fetchall()
            )
        return self._kind_of

    @staticmethod
    def _kind_key(kinds: Iterable[NodeKind] | None) -> frozenset[str] | None:
        return None if kinds is None else frozenset(NodeKind(k).value for k in kinds)

    def text_search(
        self, query: str, k: int, kinds: Iterable[NodeKind] | None = None
    ) -> list[ScoredId]:
        """Ranks like InMemoryLTM: tf-idf or Okapi BM25 (archive.ltm.textrank). FTS5 only
        selects the candidate rows; term counts come from re-tokenising their stored body with
        archive.casefold.tokens, so the numbers match the in-memory store whenever FTS5 and that
        tokenizer agree on word boundaries (plain words; `_` and similar differ). Only this
        user's current nodes count: statistics (N, avgdl, df) never see other users."""
        with self._fast():
            key = self._kind_key(kinds)
            q = set(tokens(query))
            match = _fts_query(query)
            if k <= 0 or not q or match is None:
                return []
            kind_of = self._kinds()
            docs: dict[str, tuple[Counter[str], int]] = {}
            for nid, body in self._db.execute(
                "SELECT id, body FROM nodes_fts WHERE nodes_fts MATCH ?", (match,)
            ):
                kd = kind_of.get(nid)
                if kd is None or (key is not None and kd not in key):
                    continue
                doc = self._counted.get(nid)
                if doc is None:
                    toks = tokens(body)
                    doc = (Counter(toks), len(toks) or 1)
                    if len(self._counted) < COUNTED_MAX:
                        self._counted[nid] = doc
                docs[nid] = doc
            df = Counter(t for c, _ in docs.values() for t in q if t in c)
            if self.text_rank == "bm25":
                hits = self._bm25(q, docs, df, key)
            else:
                n = sum(1 for kd in kind_of.values() if key is None or kd in key)
                hits = self._tfidf(q, docs, df, n)
            hits.sort(key=lambda h: (-h.score, h.id))
            return hits[:k]

    @staticmethod
    def _tfidf(q: set[str], docs: dict[str, tuple[Counter[str], int]], df: Counter[str], n: int) -> list[ScoredId]:
        hits = []
        for i, (c, dl) in docs.items():
            s = sum((c[t] / dl) * math.log(1 + n / df[t]) for t in q if t in c)
            if s > 0:
                hits.append(ScoredId(i, s))
        return hits

    def _bm25(self, q: set[str], docs: dict[str, tuple[Counter[str], int]], df: Counter[str],
              key: frozenset[str] | None) -> list[ScoredId]:
        if self._text_stats is None:
            kind_of = self._kinds()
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
        return hits

    def doc_freq(self, term: str, kinds: Iterable[NodeKind] | None = None) -> tuple[int, int]:
        """(documents containing `term`, documents) among `kinds` (None = all); for PRF idf."""
        with self._fast():
            key = self._kind_key(kinds)
            kind_of = self._kinds()
            if self._df is None:
                df: dict[str, Counter[str]] = {}
                for nid, body in self._db.execute("SELECT id, body FROM nodes_fts"):
                    kd = kind_of.get(nid)
                    if kd is not None:
                        df.setdefault(kd, Counter()).update(set(tokens(body)))
                self._df = df
            n = sum(1 for kd in kind_of.values() if key is None or kd in key)
            return sum(c[term] for kd, c in self._df.items() if key is None or kd in key), n

    # ---------------------------------------------------- episodes, access
    def add_episode(self, episode: Episode) -> Episode:
        if not self.ns:
            _check_id(episode.id)
        with self._fast():
            at = to_us(episode.occurred_at) if episode.occurred_at else self._now()
            with self.tx() as db:
                if db.execute("SELECT 1 FROM episodes WHERE id = ?", (episode.id,)).fetchone():
                    raise DuplicateId(episode.id)
                db.execute(
                    f"INSERT INTO episodes ({_EP_COLS}, user) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (episode.id, episode.role, episode.content, episode.task_id, at,
                     _json(list(episode.mentions)), _json(episode.attrs), self.user),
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
        with self._fast():
            where, params = ["user = ?"], [self.user]
            if task_id is not None:
                where.append("task_id = ?")
                params.append(task_id)
            if since is not None:
                where.append("occurred_at >= ?")
                params.append(to_us(since))
            if until is not None:
                where.append("occurred_at < ?")
                params.append(to_us(until))
            sql = (f"SELECT {_EP_COLS} FROM episodes WHERE {' AND '.join(where)} "
                   "ORDER BY occurred_at DESC, id DESC")
            if limit is not None:
                sql += f" LIMIT {int(limit)}"
            rows = self._db.execute(sql, params).fetchall()
            return [self._episode(r) for r in reversed(rows)]

    def get_episode(self, episode_id: str) -> Episode | None:
        with self._fast():
            row = self._db.execute(
                f"SELECT {_EP_COLS} FROM episodes WHERE id = ? AND user = ?", (episode_id, self.user)
            ).fetchone()
            return None if row is None else self._episode(row)

    def episode_search(self, query: str, k: int) -> list[ScoredId]:
        with self._fast():
            q = set(tokens(query))
            match = _fts_query(query)
            if k <= 0 or not q or match is None:
                return []
            owned = {r[0] for r in self._db.execute("SELECT id FROM episodes WHERE user = ?", (self.user,))}
            docs: dict[str, tuple[Counter[str], int]] = {}
            for eid, body in self._db.execute(
                "SELECT id, body FROM episodes_fts WHERE episodes_fts MATCH ?", (match,)
            ):
                if eid in owned:
                    toks = tokens(body)
                    docs[eid] = (Counter(toks), len(toks) or 1)
            df = Counter(t for c, _ in docs.values() for t in q if t in c)
            hits = self._tfidf(q, docs, df, len(owned))
            hits.sort(key=lambda h: (-h.score, h.id))
            return hits[:k]

    def log_access(
        self, node_ids: Iterable[str], reason: AccessReason, task_id: str | None = None
    ) -> None:
        with self._fast():
            ids = list(node_ids)
            reason = AccessReason(reason)
            now = self._now()
            kind_of = self._kinds()
            for i in ids:
                if i not in kind_of and not self._exists(i):
                    raise NotFound(i)
            if self.core.snapshot:  # inside a read snapshot: written when it ends
                self.core.pending_access.append((ids, reason.value, task_id, now))
                return
            with self.tx() as db:
                db.executemany(
                    "INSERT INTO access_log (node_id, at, reason, task_id) VALUES (?, ?, ?, ?)",
                    [(i, now, reason.value, task_id) for i in ids],
                )

    def access_history(self, node_id: str) -> list[AccessEvent]:
        with self._fast():
            if not self._exists(node_id):
                return []
            rows = self._db.execute(
                "SELECT node_id, at, reason, task_id FROM access_log WHERE node_id = ? ORDER BY seq",
                (node_id,),
            ).fetchall()
            return [AccessEvent(n, from_us(at), AccessReason(r), t) for n, at, r, t in rows]

    # ---------------------------------------------------------- date cache
    def dated_text(self, node: Node, compute) -> str:
        """Text of `node` with relative dates resolved (`compute(node) -> str`), remembered per
        node version in the file. A hit costs no regex work."""
        with self._fast():
            hit = self._dates.get(node.id)
            if hit is not None and hit[0] == node.version:
                return node.text if hit[1] is None else hit[1]
            row = self._db.execute(
                "SELECT version, text FROM node_dates WHERE id = ?", (node.id,)
            ).fetchone()
            if row is not None and row[0] == node.version:
                self._dates[node.id] = (row[0], row[1])
                return node.text if row[1] is None else row[1]
            text = compute(node)
            self.set_dated(node, None if text == node.text else text)
            return text

    def set_dated(self, node: Node, text: str | None) -> None:
        """Remember the resolved text of a node version (None: nothing to resolve)."""
        with self._fast():
            self._dates[node.id] = (node.version, text)
            if self.core.snapshot:
                self.core.pending_dates.append((node.id, node.version, text))
            else:
                with self.tx() as db:
                    db.execute("INSERT OR REPLACE INTO node_dates VALUES (?, ?, ?)",
                               (node.id, node.version, text))

    # ----------------------------------------------------- hard operations
    def _chunks(self, ids: list[str], n: int = 400):
        for i in range(0, len(ids), n):
            chunk = ids[i : i + n]
            yield chunk, ",".join("?" * len(chunk))

    def purge_nodes(self, node_ids: Iterable[str]) -> dict[str, int]:
        """Remove nodes of this user for good: every version, vector, text index entry, edge,
        access record, date cache entry and every episode that mentions them. Unknown ids are
        skipped. Returns the number of rows removed per kind of data."""
        with self._fast():
            want = sorted(set(node_ids))
            out = dict.fromkeys(("nodes", "versions", "vectors", "edges", "access", "episodes", "dates"), 0)
            with self.tx() as db:
                ids: list[str] = []
                for chunk, marks in self._chunks(want):
                    ids += [r[0] for r in db.execute(
                        f"SELECT DISTINCT id FROM nodes WHERE user = ? AND id IN ({marks})", [self.user, *chunk])]
                for chunk, marks in self._chunks(ids):
                    cur = db.execute(f"DELETE FROM nodes WHERE user = ? AND id IN ({marks})", [self.user, *chunk])
                    out["versions"] += cur.rowcount
                    out["vectors"] += db.execute(f"DELETE FROM vectors WHERE node_id IN ({marks})", chunk).rowcount
                    db.execute(f"DELETE FROM nodes_fts WHERE id IN ({marks})", chunk)
                    out["edges"] += db.execute(
                        f"DELETE FROM edges WHERE src IN ({marks}) OR dst IN ({marks})", chunk + chunk).rowcount
                    out["access"] += db.execute(f"DELETE FROM access_log WHERE node_id IN ({marks})", chunk).rowcount
                    out["dates"] += db.execute(f"DELETE FROM node_dates WHERE id IN ({marks})", chunk).rowcount
                gone = set(ids)
                c = self.core
                c.pending_access[:] = [(i2, r, t, n) for (i2, r, t, n) in
                                       ((([x for x in i if x not in gone]), r, t, n) for i, r, t, n in c.pending_access)
                                       if i2]
                c.pending_dates[:] = [d for d in c.pending_dates if d[0] not in gone]
                out["nodes"] = len(ids)
                out["versions"] -= len(ids)
                out["episodes"] = self._purge_episodes_of(db, ids)
                if ids:
                    self._scrub()
                    self._touch()
                    self._reset_caches()
            return out

    def _purge_episodes_of(self, db: sqlite3.Connection, ids: list[str]) -> int:
        n = 0
        if not db.execute("SELECT 1 FROM episodes WHERE user = ? LIMIT 1", (self.user,)).fetchone():
            return 0
        for nid in ids:
            eps = [r[0] for r in db.execute(
                "SELECT id FROM episodes WHERE user = ? AND EXISTS "
                "(SELECT 1 FROM json_each(episodes.mentions) WHERE value = ?)", (self.user, nid))]
            for chunk, marks in self._chunks(eps):
                n += db.execute(f"DELETE FROM episodes WHERE id IN ({marks})", chunk).rowcount
                db.execute(f"DELETE FROM episodes_fts WHERE id IN ({marks})", chunk)
        return n

    def purge_user(self) -> dict[str, int]:
        """Remove everything of this view's user (nodes, edges, vectors, episodes, ...)."""
        with self._fast():
            with self.tx() as db:
                ids = [r[0] for r in db.execute("SELECT DISTINCT id FROM nodes WHERE user = ?", (self.user,))]
                out = self.purge_nodes(ids)
                eps = [r[0] for r in db.execute("SELECT id FROM episodes WHERE user = ?", (self.user,))]
                for chunk, marks in self._chunks(eps):
                    out["episodes"] += db.execute(f"DELETE FROM episodes WHERE id IN ({marks})", chunk).rowcount
                    db.execute(f"DELETE FROM episodes_fts WHERE id IN ({marks})", chunk)
                if eps:
                    self._scrub()
                    self._touch()
            return out

    def rewrite_node(
        self,
        node_id: str,
        *,
        label: str | None = None,
        text: str | None = None,
        attrs: dict[str, Any] | None = None,
        vector: Vector | None = None,
        index_extra: str = "",
    ) -> Node:
        """Change a node in place WITHOUT keeping the old text: older versions are removed, the
        text index entry and vector are replaced, the date cache entry and every episode that
        mentions the node are dropped. The version number still goes up by one."""
        with self._fast():
            v = None if vector is None else check_vector(vector, self._dim)
            now = self._now()
            with self.tx() as db:
                cur = self.get_node(node_id)
                if cur is None:
                    raise NotFound(node_id)
                new_label = cur.label if label is None else label
                new_text = cur.text if text is None else text
                new_attrs = cur.attrs if attrs is None else attrs
                db.execute("DELETE FROM nodes WHERE id = ? AND user = ? AND valid_to IS NOT NULL",
                           (node_id, self.user))
                db.execute(
                    "UPDATE nodes SET label = ?, text = ?, attrs = ?, version = ?, valid_from = ? "
                    "WHERE id = ? AND user = ? AND valid_to IS NULL",
                    (new_label, new_text, _json(new_attrs), cur.version + 1, now, node_id, self.user),
                )
                db.execute("DELETE FROM nodes_fts WHERE id = ?", (node_id,))
                db.execute("INSERT INTO nodes_fts (id, body) VALUES (?, ?)",
                           (node_id, _node_body(new_label, new_text, index_extra)))
                if v is not None:
                    self._put_vector(node_id, v)
                db.execute("DELETE FROM node_dates WHERE id = ?", (node_id,))
                self._purge_episodes_of(db, [node_id])
                self._scrub()
                self._touch()
                self._reset_caches()
            return self.get_node(node_id)

    def reindex_node(self, node_id: str, vector: Vector, index_extra: str = "") -> None:
        """Replace the vector and text index entry of a node whose own text did not change (its
        index text did: the previous turn is part of it)."""
        with self._fast():
            v = check_vector(vector, self._dim)
            with self.tx() as db:
                cur = self.get_node(node_id)
                if cur is None:
                    raise NotFound(node_id)
                db.execute("DELETE FROM nodes_fts WHERE id = ?", (node_id,))
                db.execute("INSERT INTO nodes_fts (id, body) VALUES (?, ?)",
                           (node_id, _node_body(cur.label, cur.text, index_extra)))
                self._put_vector(node_id, v)
                self._scrub()
                self._touch()
                self._reset_caches()

    def _scrub(self) -> None:
        """Ask for the text indexes to be merged once, at the end of the running transaction."""
        self.core.scrub = True

    def checkpoint(self) -> bool:
        """Fold the write-ahead log into the file and truncate it, so no old page image is left
        in the -wal file. False when another connection still reads (the log is then kept)."""
        with self._fast():
            if self.core.wdepth or self.core.snapshot:
                return False
            row = self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            return bool(row) and row[0] == 0

    def vacuum(self) -> None:
        """Rewrite the whole file (optional; reclaims space)."""
        with self._fast():
            self._db.execute("VACUUM")

    def users(self) -> list[str]:
        """Every user that has data in the file."""
        with self._fast():
            rows = self._db.execute(
                "SELECT user FROM nodes UNION SELECT user FROM episodes ORDER BY user"
            ).fetchall()
            return [r[0] for r in rows]

    def close(self) -> None:
        c = self.core
        with c.lock:
            c.views.discard(self)
            c.refs -= 1
            if c.refs <= 0:
                try:
                    c.db.close()
                except sqlite3.Error:
                    pass


class UserStore:
    """The store as one non-default user sees it. The file keeps that user's ids as
    "<user>\\x1f<id>", so the user's ids never meet another user's (the same session id can be used
    by two users) and a failed write never tells one user what another has. Every id that goes in
    gets the prefix, every id that comes out loses it; the rest is the user-filtered SQLiteLTM."""

    _PASS = ("text_rank", "bm25_k1", "bm25_b")

    def __init__(self, raw: SQLiteLTM) -> None:
        raw.ns = True
        object.__setattr__(self, "_r", raw)
        object.__setattr__(self, "_pre", raw.user + SEP)
        object.__setattr__(self, "_n", len(raw.user) + 1)

    def __getattr__(self, name: str):
        return getattr(self._r, name)

    def __setattr__(self, name: str, value) -> None:
        if name in self._PASS:
            setattr(self._r, name, value)
        else:
            object.__setattr__(self, name, value)

    def _i(self, x: str) -> str:
        return self._pre + x

    def _o(self, x: str) -> str:
        return x[self._n :]

    def _node(self, n: Node | None) -> Node | None:
        return None if n is None else replace(n, id=n.id[self._n :])

    def _edge(self, e: Edge) -> Edge:
        return replace(e, id=e.id[self._n :], src=e.src[self._n :], dst=e.dst[self._n :])

    def _ep(self, e: Episode | None) -> Episode | None:
        return None if e is None else replace(e, id=e.id[self._n :], mentions=tuple(m[self._n :] for m in e.mentions))

    def _scored(self, hits: list[ScoredId]) -> list[ScoredId]:
        return [ScoredId(h.id[self._n :], h.score) for h in hits]

    # nodes
    def add_node(self, node: Node, vector: Vector | None = None, index_extra: str = "") -> Node:
        _check_id(node.id)
        return self._node(self._r.add_node(replace(node, id=self._i(node.id)), vector, index_extra))

    def get_node(self, node_id: str, as_of: datetime | None = None) -> Node | None:
        return self._node(self._r.get_node(self._i(node_id), as_of))

    def get_nodes(self, node_ids: Iterable[str]) -> list[Node]:
        return [self._node(n) for n in self._r.get_nodes([self._i(x) for x in node_ids])]

    def update_node(self, node_id: str, **kw: Any) -> Node:
        return self._node(self._r.update_node(self._i(node_id), **kw))

    def node_history(self, node_id: str) -> list[Node]:
        return [self._node(n) for n in self._r.node_history(self._i(node_id))]

    def node_ids(self, kinds: Iterable[NodeKind] | None = None) -> list[str]:
        return [self._o(x) for x in self._r.node_ids(kinds)]

    def count_nodes(self) -> int:
        return self._r.count_nodes()

    # edges
    def add_edge(self, edge: Edge) -> Edge:
        _check_id(edge.id)
        return self._edge(self._r.add_edge(replace(edge, id=self._i(edge.id), src=self._i(edge.src), dst=self._i(edge.dst))))

    def close_edge(self, edge_id: str) -> None:
        self._r.close_edge(self._i(edge_id))

    def edges_of(self, node_id: str, direction: str = "both") -> list[Edge]:
        return [self._edge(e) for e in self._r.edges_of(self._i(node_id), direction)]

    def degree(self, node_id: str) -> int:
        return self._r.degree(self._i(node_id))

    # vectors and search
    def get_vector(self, node_id: str) -> Vector | None:
        return self._r.get_vector(self._i(node_id))

    def knn(self, vector: Vector, k: int, kinds: Iterable[NodeKind] | None = None, exclude: Iterable[str] = ()) -> list[ScoredId]:
        return self._scored(self._r.knn(vector, k, kinds, [self._i(x) for x in exclude]))

    def text_search(self, query: str, k: int, kinds: Iterable[NodeKind] | None = None) -> list[ScoredId]:
        return self._scored(self._r.text_search(query, k, kinds))

    # episodes, access
    def add_episode(self, episode: Episode) -> Episode:
        _check_id(episode.id)
        e = replace(episode, id=self._i(episode.id), mentions=tuple(self._i(m) for m in episode.mentions))
        return self._ep(self._r.add_episode(e))

    def episodes(self, *a: Any, **kw: Any) -> list[Episode]:
        return [self._ep(e) for e in self._r.episodes(*a, **kw)]

    def get_episode(self, episode_id: str) -> Episode | None:
        return self._ep(self._r.get_episode(self._i(episode_id)))

    def episode_search(self, query: str, k: int) -> list[ScoredId]:
        return self._scored(self._r.episode_search(query, k))

    def log_access(self, node_ids: Iterable[str], reason: AccessReason, task_id: str | None = None) -> None:
        self._r.log_access([self._i(x) for x in node_ids], reason, task_id)

    def access_history(self, node_id: str) -> list[AccessEvent]:
        return [replace(a, node_id=self._o(a.node_id)) for a in self._r.access_history(self._i(node_id))]

    # date cache
    def dated_text(self, node: Node, compute) -> str:
        return self._r.dated_text(replace(node, id=self._i(node.id)), compute)

    def set_dated(self, node: Node, text: str | None) -> None:
        self._r.set_dated(replace(node, id=self._i(node.id)), text)

    # hard operations
    def purge_nodes(self, node_ids: Iterable[str]) -> dict[str, int]:
        return self._r.purge_nodes([self._i(x) for x in node_ids])

    def rewrite_node(self, node_id: str, **kw: Any) -> Node:
        return self._node(self._r.rewrite_node(self._i(node_id), **kw))

    def reindex_node(self, node_id: str, vector: Vector, index_extra: str = "") -> None:
        self._r.reindex_node(self._i(node_id), vector, index_extra)
