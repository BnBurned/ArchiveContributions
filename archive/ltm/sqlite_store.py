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

Access records are written one row per call (`access_call`), its node ids as compressed JSON
beside it (`access_tail`). Every `LOG_BLOCK` calls the ids are turned round, once, into one row per
node (`access_index`: which calls of the block hold it) and leave `access_tail`, so that one node's
records are found and removed without reading the log. `access_log`, one row per node and record, is what earlier versions wrote; it is still read and cleaned.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import threading
import time
import weakref
import zlib
from collections import Counter, defaultdict
from bisect import bisect_left, insort
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from archive.casefold import index_text, tokens
from archive.ltm.wordindex import KIND_CODE, WordIndex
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
from archive.shorten import shorten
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
    # one row per log_access call
    """CREATE TABLE IF NOT EXISTS access_call (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, user TEXT NOT NULL, at INTEGER NOT NULL, reason TEXT NOT NULL,
  task_id TEXT)""",
    # the ids of a call not indexed yet (compressed JSON); apart, so that indexing frees whole pages
    "CREATE TABLE IF NOT EXISTS access_tail (seq INTEGER PRIMARY KEY, ids BLOB NOT NULL)",
    # rows: one byte per record of the node in the block, the row's place in it
    """CREATE TABLE IF NOT EXISTS access_index (
  id TEXT NOT NULL, block INTEGER NOT NULL, rows BLOB NOT NULL, PRIMARY KEY (id, block)) WITHOUT ROWID""",
    # also run by versions without these tables: the index loses a removed node at once; the ids
    # not yet indexed are cleaned at the next open
    """CREATE TRIGGER IF NOT EXISTS access_gone AFTER DELETE ON nodes
  WHEN NOT EXISTS (SELECT 1 FROM nodes WHERE id = OLD.id)
  BEGIN DELETE FROM access_index WHERE id = OLD.id;
    INSERT OR REPLACE INTO meta VALUES ('log_sweep', '1'); END""",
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
    return index_text(f"{label} {label} {extra} {text}" if extra else f"{label} {label} {text}")


_UNSET = object()
_check_id = check_id


COUNTED_MAX = 50_000  # nodes whose term counts a view keeps in RAM
REBUILD_AFTER = 16  # searches on unchanged content before a word index lost to a write is rebuilt


_CORES: weakref.WeakSet[_Core] = weakref.WeakSet()  # every open connection of this process
LOG_BATCH = 16  # this many queued access records are written at the end of the read that queues one
LOG_CAP = 1_000  # and this many are kept at most (the oldest go) while the file cannot be written
LOG_BLOCK = 128  # rows indexed together (at most 256: a place in the block is one byte)


def _pack_ids(ids: list[str]) -> bytes:
    return zlib.compress(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode(), 1)


def _unpack_ids(blob: bytes) -> list[str]:
    return json.loads(zlib.decompress(blob))


def _alive(db: sqlite3.Connection, ids: list[str], at: int) -> list[str]:
    """The ids of `ids` whose node existed at `at`: not removed (or removed and made again) since."""
    found = {r[0] for r in db.execute(
        "SELECT id FROM nodes WHERE id IN (SELECT value FROM json_each(?)) AND valid_from <= ?",
        (json.dumps(ids), at))}
    return [i for i in ids if i in found]


def _read_gen(db: sqlite3.Connection) -> int:
    try:
        row = db.execute("SELECT value FROM meta WHERE key = 'gen'").fetchone()
    except sqlite3.OperationalError:
        return 0
    return int(row[0]) if row else 0


def _insert_batches(db: sqlite3.Connection, rows: list[tuple]) -> None:
    """`rows`: (user, at, reason, task_id, packed ids)."""
    for *call, ids in rows:
        seq = db.execute("INSERT INTO access_call (user, at, reason, task_id) VALUES (?, ?, ?, ?)", call).lastrowid
        db.execute("INSERT INTO access_tail VALUES (?, ?)", (seq, ids))
    _index_full_blocks(db)


def _indexed(db: sqlite3.Connection) -> int:
    """The last call number that is in `access_index`."""
    row = db.execute("SELECT value FROM meta WHERE key = 'log_indexed'").fetchone()
    return int(row[0]) if row else 0


def _index_full_blocks(db: sqlite3.Connection) -> None:
    done = _indexed(db)  # call numbers are never used twice, so a full block stays as it is
    last = db.execute("SELECT MAX(seq) FROM access_call").fetchone()[0] or 0
    while last - done >= LOG_BLOCK:
        if db.execute("SELECT 1 FROM meta WHERE key = 'log_sweep'").fetchone():
            _clean_rows(db, set(), removed_nodes=True)
            db.execute("DELETE FROM meta WHERE key = 'log_sweep'")
        of_node: defaultdict[str, bytearray] = defaultdict(bytearray)
        for seq, blob in db.execute(
            "SELECT seq, ids FROM access_tail WHERE seq <= ?", (done + LOG_BLOCK,)
        ).fetchall():
            for i in _unpack_ids(blob):
                of_node[i].append(seq - done - 1)
        db.executemany("INSERT INTO access_index VALUES (?, ?, ?)",
                       [(i, done // LOG_BLOCK, bytes(of_node[i])) for i in sorted(of_node)])
        db.execute("DELETE FROM access_tail WHERE seq <= ?", (done + LOG_BLOCK,))
        done += LOG_BLOCK
        db.execute("INSERT OR REPLACE INTO meta VALUES ('log_indexed', ?)", (str(done),))


def _clean_rows(db: sqlite3.Connection, gone: set[str], removed_nodes: bool) -> int:
    """Take the ids of `gone` (`removed_nodes`: and every id without a node) out of the calls that
    are not indexed yet. Returns the number of records of `gone` removed. `removed_nodes` also
    drops every call of a user who has no node left: an earlier version may have forgotten them."""
    if removed_nodes:
        nobody = "user NOT IN (SELECT user FROM nodes)"
        db.execute(f"DELETE FROM access_tail WHERE seq IN (SELECT seq FROM access_call WHERE {nobody})")
        db.execute(f"DELETE FROM access_call WHERE {nobody}")
    rows = db.execute("SELECT seq, ids FROM access_tail").fetchall()
    nodes = {r[0] for r in db.execute("SELECT id FROM nodes")} if removed_nodes else None
    removed, drop, change = 0, [], []
    for seq, blob in rows:
        ids = _unpack_ids(blob)
        kept = [i for i in ids if i not in gone and (nodes is None or i in nodes)]
        if len(kept) == len(ids):
            continue
        removed += sum(1 for i in ids if i in gone)
        if kept:
            change.append((_pack_ids(kept), seq))
        else:
            drop.append((seq,))
    db.executemany("UPDATE access_tail SET ids = ? WHERE seq = ?", change)
    db.executemany("DELETE FROM access_tail WHERE seq = ?", drop)
    db.executemany("DELETE FROM access_call WHERE seq = ?", drop)
    return removed


def _write_pending(db: sqlite3.Connection, access: list, dates: list) -> None:
    """Insert queued access records and date-cache entries into the open transaction. A node that
    was removed (or removed and made again) in the meantime, by any connection, gets nothing."""
    if access:
        gen, rows = _read_gen(db), []
        for user, at, reason, task, ids, seen in access:
            if seen != gen:  # the content changed since the read: look at every id
                ids = _alive(db, ids, at)
            if ids:
                rows.append((user, at, reason, task, _pack_ids(ids)))
        _insert_batches(db, rows)
    db.executemany(
        "INSERT OR REPLACE INTO node_dates SELECT ?1, ?2, ?3 "
        "WHERE EXISTS (SELECT 1 FROM nodes WHERE id = ?1 AND version = ?2 AND valid_to IS NULL AND valid_from = ?4)",
        dates,
    )


def _flush(db: sqlite3.Connection, lock, access: list, dates: list, wait_s: float, pid: int) -> None:
    """Write what is queued in a transaction of its own, waiting `wait_s` for the file lock. A
    locked or read-only file raises nothing: the rows stay queued. It does not change the content,
    so no cache anywhere is dropped."""
    if os.getpid() != pid or not lock.acquire(timeout=wait_s):  # (a fork's copy is the parent's)
        return
    try:
        if db.in_transaction or not (access or dates):
            return
        db.execute(f"PRAGMA busy_timeout={max(1, int(wait_s * 1000))}")
        try:
            db.execute("BEGIN IMMEDIATE")
            _write_pending(db, access, dates)
            db.execute("COMMIT")
            access.clear()
            dates.clear()
        except sqlite3.Error:
            del access[: max(0, len(access) - LOG_CAP)]
            del dates[: max(0, len(dates) - LOG_CAP)]
        finally:  # whatever went wrong, no transaction stays open
            if db.in_transaction:
                db.execute("ROLLBACK")
    except sqlite3.Error:  # closed, or broken: the log is not worth an error
        pass
    finally:
        lock.release()


class _Lock:
    """The connection's re-entrant lock. A removal told by another connection while it is held is
    handled by the holder as it releases: before the release, so that no waiting thread gets in
    between, and once more after it for one told meanwhile."""

    __slots__ = ("raw", "core")

    def __init__(self, core: _Core) -> None:
        self.raw = threading.RLock()
        self.core = weakref.ref(core)  # weak: the core's finalizer holds the lock

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        return self.raw.acquire(blocking, timeout)

    def release(self) -> None:
        core = self.core()
        if core is None or not core.stale_users:
            self.raw.release()
        else:
            try:
                core.drop_removed()
            finally:
                self.raw.release()
        if core is not None and core.stale_users:
            core.apply_removals()

    def __enter__(self) -> bool:
        return self.raw.acquire()

    def __exit__(self, *exc: object) -> None:
        self.release()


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
        self.lock = _Lock(self)
        self.wdepth = 0  # write transaction depth (1 = outermost)
        self.odepth = 0  # nested operations (reads and writes)
        self.snapshot = False  # a read snapshot is open (writes are buffered)
        self.dirty = False
        self.scrub = False  # words were deleted: merge the text indexes before COMMIT
        self.epoch = 0  # bumped by every committed content change of this process
        self.refs = 0
        self.views: weakref.WeakSet[SQLiteLTM] = weakref.WeakSet()
        self.writers: dict[str, set[SQLiteLTM]] = {}  # user -> views that changed it, this transaction
        self.closed = False
        # queued: [user, at, reason, task, node ids, change counter seen] per log_access call, and
        # (node id, version, dated text, birth). The two lists are only ever changed in place: the
        # finalizer holds them
        self.pending_access: list[list] = []
        self.pending_dates: list[tuple[str, int, str | None, int | None]] = []
        self.removed: set[str] = set()  # users whose text the running transaction removed
        self.log_gone: set[str] | None = None  # inside `one_log_scan`: purged ids still to take out
        self.stale_users: set[str] = set()  # the same, told by another connection, not yet handled
        self.pid = os.getpid()
        self.file = None if path == ":memory:" else os.path.realpath(path)
        # runs when the core is collected without close, and at interpreter exit
        self.finalizer = weakref.finalize(
            self, _flush, self.db, self.lock, self.pending_access, self.pending_dates, busy_s, self.pid)
        _CORES.add(self)

    def peers(self) -> list[_Core]:
        """Other connections of this process to the same file."""
        if self.file is None:
            return []
        return [c for c in list(_CORES) if c is not self and c.file == self.file and not c.closed]

    def prune_log(self) -> None:
        """Forget the queued ids of nodes that are gone (the content changed since they were read)."""
        if not self.pending_access or self.closed:
            return
        try:
            gen = _read_gen(self.db)
            for row in self.pending_access:
                if row[5] != gen:
                    row[4], row[5] = _alive(self.db, row[4], row[1]), gen
        except sqlite3.Error:  # they are looked at again when they are written
            return
        self.pending_access[:] = [r for r in self.pending_access if r[4]]

    def flush_dates(self) -> None:
        """Write the queued date-cache entries (only a read that resolved new dates has any)."""
        _flush(self.db, self.lock, [], self.pending_dates, 0.001, self.pid)
        self.busy_now = -1.0
        self.set_busy(self.busy_s)

    def flush(self, wait_s: float) -> None:
        """Write the queued rows now, unless this thread is inside a transaction or a read
        snapshot. Another thread's is waited for, `wait_s` at most: it is looked at with the lock."""
        if os.getpid() != self.pid or not (self.pending_access or self.pending_dates):
            return
        if not self.lock.acquire(timeout=wait_s):
            return
        try:
            if self.wdepth or self.snapshot or self.closed:
                return
            _flush(self.db, self.lock, self.pending_access, self.pending_dates, wait_s, self.pid)
            self.busy_now = -1.0  # _flush set its own busy_timeout
            self.set_busy(self.busy_s)
        finally:
            self.lock.release()

    def _removed_elsewhere(self, users: set[str]) -> None:
        """After a commit that removed text: the other connections drop their copies now, not at
        their next operation; one that is in use does it when its operation ends."""
        for peer in self.peers():
            peer.stale_users.update(users)  # in place: its own thread may be taking from it
            peer.apply_removals()

    def apply_removals(self) -> None:
        """Drop the copies of text another connection removed, unless the connection is in use:
        then whoever holds the lock does it as it releases (`_Lock.release`)."""
        while self.stale_users and self.lock.raw.acquire(blocking=False):
            try:
                if self.wdepth or self.odepth or self.closed:
                    return  # this thread's own operation: it releases later
                self.drop_removed()
            finally:
                self.lock.raw.release()

    def drop_removed(self) -> None:
        """The work of `apply_removals`, the lock held."""
        if self.wdepth or self.odepth or self.closed:
            return
        users = set()
        while self.stale_users:
            users.add(self.stale_users.pop())
        self.pending_dates.clear()
        self.prune_log()
        for v in list(self.views):
            if v.user in users:
                v._forget_copies()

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
            v._invalidate()

    def _committed(self, view: SQLiteLTM, base: tuple[int, int], gen: int) -> None:
        """After a commit that changed content: move on the views whose caches still hold.
        A view that was not up to date before stays behind and drops its caches at its next sync."""
        self.epoch += 1
        writers, self.writers = self.writers, {}
        if not writers:
            return
        for v in list(self.views):
            mine = writers.get(v.user)
            if mine is not None and mine != {v}:
                v._invalidate()  # another view of its user wrote: forgotten text must not stay
            elif (v is view or v.keep_cache) and (v.seen_epoch, v.seen_gen) == base:
                v.seen_epoch, v.seen_gen = self.epoch, gen
                if v._dim is None:
                    v._dim = v._read_dim()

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
                self.writers, self.removed = {}, set()
                access, dates = self.pending_access[:], self.pending_dates[:]
                self.pending_access.clear()
                self.pending_dates.clear()
                try:
                    if access or dates:  # queued rows go first: this transaction may remove them
                        _write_pending(db, access, dates)
                    view._sync()
                    base = (view.seen_epoch, view.seen_gen)
                    yield db
                except BaseException:
                    self.wdepth = 0
                    self._rollback()
                    self.pending_access[:0], self.pending_dates[:0] = access, dates
                    raise
                try:
                    gen = None
                    if self.scrub:
                        self._merge_text_indexes()
                    if self.dirty:
                        db.execute("UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'words_gen' AND "
                                   "CAST(value AS INTEGER) = (SELECT CAST(value AS INTEGER) FROM meta WHERE key = 'gen')")
                        db.execute("UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'gen'")
                        gen = int(db.execute("SELECT value FROM meta WHERE key = 'gen'").fetchone()[0])
                    db.execute("COMMIT")
                except BaseException:
                    self.wdepth = 0
                    self._rollback()
                    self.pending_access[:0], self.pending_dates[:0] = access, dates
                    raise
                self.wdepth = 0
                if self.dirty:
                    self._committed(view, base, gen)
                if self.removed:
                    self._removed_elsewhere(self.removed)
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

    __slots__ = ("v", "snap", "outer", "began", "marks")

    def __init__(self, view: SQLiteLTM, snapshot: bool) -> None:
        self.v, self.snap, self.began = view, snapshot, False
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
                    self.marks = len(c.pending_access), len(c.pending_dates)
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
                    if et is not None:  # a failed operation logs nothing
                        del c.pending_access[self.marks[0] :]
                        del c.pending_dates[self.marks[1] :]
                    else:
                        if c.pending_dates:
                            c.flush_dates()  # never waits for another process
                        if len(c.pending_access) >= LOG_BATCH:
                            c.flush(0.001)  # never waits for another process either
        finally:
            if c.odepth == 0:
                c.owner = None
                if not self.v.ram_links:
                    self.v._adj = {}  # kept for one operation only
            c.release()
        return False


class SQLiteLTM:
    ram_index = False  # the switches of set_cache
    keep_cache = False
    ram_links = True
    _words: WordIndex | None = None
    _wait = 0  # searches left before a word index lost to a write is built again

    def __init__(
        self,
        path: str | os.PathLike[str] | None,
        embedder_id: str,
        clock: Clock = utcnow,
        *,
        user: str = "",
        lock_timeout: float = 10.0,
        hooks: tuple | None = None,
        _core: _Core | None = None,
    ) -> None:
        """`user`: the view's user ("" = the single-user behaviour of earlier versions).
        `lock_timeout`: seconds to wait for the file lock or the in-process lock before
        LockTimeout. `hooks`: (is_current(db) -> bool, migrate(db)) of a layer that keeps its own
        tables in the file; migrate runs in the same transaction as the schema upgrade."""
        self._clock = clock
        self.user = user
        self.ns = False  # True when a UserStore prefixes the ids (they then contain the separator)
        self.embedder_id = embedder_id
        self.lock_timeout = lock_timeout
        self.hooks = hooks
        self.length: int | None = None  # search with this many numbers of each vector (None: all)
        self.seen_epoch, self.seen_gen = -1, -1
        self._watchers: list[weakref.WeakMethod] = []  # told when text of this user is removed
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
        ) and db.execute("SELECT 1 FROM sqlite_master WHERE name = 'access_index'").fetchone():
            if "log_sweep" in meta:
                self._sweep_log()
            if meta.get("words_gen") != meta.get("gen"):
                self._reword()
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
            self._reword_rows(db)
            self.core.dirty = True

    # The word indexes follow casefold.index_text. meta 'words_gen' is the change counter up to which
    # that is known: each write here takes it along, an earlier version's write leaves it behind,
    # and the next open looks again. Only rows with non-ASCII text can differ.
    @staticmethod
    def _stale_words(db: sqlite3.Connection) -> list[tuple[str, str, int]]:
        """(table, new body, rowid) of the index rows made by an earlier rule."""
        out = []
        for table in ("nodes_fts", "episodes_fts"):
            for rowid, body in db.execute(
                f"SELECT rowid, body FROM {table} WHERE length(body) <> length(CAST(body AS BLOB))"
            ):
                new = index_text(body)
                if new != body:
                    out.append((table, new, rowid))
        return out

    def _reword_rows(self, db: sqlite3.Connection) -> bool:
        stale = self._stale_words(db)
        for table, body, rowid in stale:
            db.execute(f"UPDATE {table} SET body = ? WHERE rowid = ?", (body, rowid))
        db.execute("INSERT OR REPLACE INTO meta SELECT 'words_gen', value FROM meta WHERE key = 'gen'")
        return bool(stale)

    def _reword(self) -> None:
        """Bring the word indexes of an existing file up to date. A file that needs no change only
        gets the mark, and not if that would mean waiting."""
        core = self.core
        needed = bool(self._stale_words(core.db))
        core.short_wait = 0.0 if needed else 0.05
        try:
            with core.write(self) as db:
                if self._reword_rows(db):
                    core.dirty = True  # other connections drop what they read
        except (LockTimeout, sqlite3.OperationalError):
            if needed:
                raise
        finally:
            core.short_wait = 0.0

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
            None, self.embedder_id, self._clock, user=user, lock_timeout=self.lock_timeout, hooks=self.hooks,
            _core=self.core,
        )
        raw.ram_index, raw.keep_cache, raw.ram_links = self.ram_index, self.keep_cache, self.ram_links
        return raw if user == "" else UserStore(raw)

    def _reset_caches(self) -> None:
        self._matrix: tuple[list[str], np.ndarray] | None = None
        self._matrix_length: int | None = None  # the `length` the matrix was built with
        self._masks: dict[frozenset[str] | None, np.ndarray] = {}
        self._kind_of: dict[str, str] | None = None
        self._ids: list[str] | None = None  # keep_cache: every node id, sorted
        self._packed: dict = {}  # what the packers keep per node: (node object, prepared text)
        self._node_cache: dict[str, Node] = {}
        self._adj: dict[str, list[Edge]] = {}
        self._dates: dict[str, tuple[int, str | None]] = {}
        self._counted: dict[str, tuple[Counter[str], int]] = {}  # term counts of indexed nodes
        self._df: dict[str, Counter[str]] | None = None  # per kind: nodes containing a term
        self._words = None
        # keep_cache: vectors not yet merged into the matrix, its spare-capacity buffer, row kinds
        self._vec_new: dict[str, np.ndarray] = {}
        self._vec_buf: np.ndarray | None = None
        self._vec_kinds: np.ndarray | None = None
        self._dim = self._read_dim()

    def _read_dim(self) -> int | None:
        try:
            row = self.core.db.execute("SELECT value FROM meta WHERE key = 'dim'").fetchone()
        except sqlite3.OperationalError:
            return None
        return None if row is None else int(row[0])

    def _invalidate(self) -> None:
        """The content changed in a way the caches did not follow: drop them."""
        had = self._words is not None or self._wait > 0
        self._reset_caches()
        if had and self.ram_index:
            self._wait = REBUILD_AFTER

    def _forgot(self) -> None:
        """Text of this user was removed: no view of the user keeps a copy."""
        self.core.removed.add(self.user)
        for v in list(self.core.views):
            if v.user == self.user:
                v._forget_copies()
                if v.keep_cache:  # our own removal, seldom: build the index again at once
                    v._wait = 0

    def _forget_copies(self) -> None:
        self._invalidate()
        self._watchers = [w for w in self._watchers if w() is not None]
        for watcher in self._watchers:
            watcher()()

    def on_removal(self, method) -> None:
        """Call the bound `method` (held weakly) when text of this view's user is removed, so
        that whoever keeps a copy of it outside the store drops it."""
        self._watchers.append(weakref.WeakMethod(method))

    @contextmanager
    def _change(self) -> Iterator[sqlite3.Connection]:
        """`tx()` for a write through this view, whose caches must be up to date to follow it
        (the transaction may have been opened by another view)."""
        with self.tx() as db:
            self._sync()
            yield db

    def _sync(self) -> None:
        """Drop the read caches when this process or another one changed the content."""
        gen = _read_gen(self.core.db)
        if self.core.epoch != self.seen_epoch or gen != self.seen_gen:
            self._invalidate()
            if gen != self.seen_gen:
                self.core.prune_log()  # no queued id of a removed node stays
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
        self.core.writers.setdefault(self.user, set()).add(self)

    def set_cache(self, *, ram_index: bool, keep: bool, links: bool = True) -> None:
        """Speed switches of this view: search words with an index in RAM; keep the read caches
        across writes; keep edges in RAM between operations. None changes any result."""
        with self.core.lock:
            if ram_index and not self.ram_index:
                self._counted, self._df = {}, None  # the index replaces them
                self._wait = 0
            elif not ram_index:
                self._words, self._wait = None, 0
            if not keep:
                self._ids = None
            if not links:
                self._adj = {}
            self.ram_index, self.keep_cache, self.ram_links = ram_index, keep, links

    def warm(self) -> None:
        """Fill the read caches now, so the first question does not have to."""
        for fill in (self._warm_vectors, self._warm_nodes, self._warm_edges, self._warm_dates, self._warm_text):
            with self.core.lock:  # released between steps: other threads are not held up for all of it
                if self.core.closed:
                    return
                with self.op(snapshot=True):
                    fill()

    def _warm_vectors(self) -> None:
        self._mask(self._vectors()[0], frozenset())  # fills the row kinds too

    def _warm_nodes(self) -> None:
        self.get_nodes(self._kinds())

    def _warm_edges(self) -> None:
        """Every current edge of the user's nodes, read in one go (only with `ram_links`)."""
        if not self.ram_links:
            return
        kind_of = self._kinds()
        adj: dict[str, list[Edge]] = {nid: [] for nid in kind_of}
        # equal values of the rows are one object: ids, relation names, weights, times
        share = {nid: nid for nid in kind_of}.setdefault
        times: dict[int, datetime] = {}
        for eid, src, dst, rel, w, attrs, vf, vt in self._db.execute(
            f"SELECT {_EDGE_COLS} FROM edges WHERE valid_to IS NULL"
        ).fetchall():
            if src in adj or dst in adj:
                at = times.get(vf)
                if at is None:
                    at = times[vf] = from_us(vf)
                edge = Edge(eid, share(src, src), share(dst, dst), share(rel, rel), share(w, w),
                            _attrs(attrs), at, from_us(vt))
                for end in {edge.src, edge.dst}:
                    if end in adj:
                        adj[end].append(edge)
        for edges in adj.values():
            edges.sort(key=lambda e: e.id)
        self._adj = adj

    def _warm_dates(self) -> None:
        for nid, version, text in self._db.execute(
            "SELECT d.id, d.version, d.text FROM node_dates d JOIN nodes n "
            "ON n.id = d.id AND n.valid_to IS NULL AND n.user = ?", (self.user,)
        ):
            self._dates.setdefault(nid, (version, text))

    def _warm_text(self) -> None:
        if self.ram_index:
            self._wait = 0
            self._index()
            return
        kind_of = self._kinds()
        for nid, body in self._db.execute("SELECT id, body FROM nodes_fts"):
            if len(self._counted) >= COUNTED_MAX:
                break
            if nid in kind_of:
                toks = tokens(body)
                self._counted[nid] = (Counter(toks), len(toks) or 1)

    def drop_caches(self) -> None:
        """Free the RAM of this view's read caches; they are filled again when needed. Queued
        log rows are written now, if the file takes them at once."""
        with self.core.lock:
            if not self.core.closed:
                self.core.flush(0.001)
                self._reset_caches()
                self._wait = 0

    # -------------------------------------------------- caches that follow writes
    def _old_body(self, node_id: str) -> str | None:
        """The indexed text a change is about to replace, when a kept cache was built from it."""
        if not self.keep_cache or (self._words is None and self._df is None):
            return None
        row = self._db.execute("SELECT body FROM nodes_fts WHERE id = ?", (node_id,)).fetchone()
        return None if row is None else row[0]

    def _text_changed(self, node_id: str, kind: str, old: str | None, body: str, *, new: bool) -> None:
        """A node's index text was added (`new`) or replaced (`old` -> `body`)."""
        self._counted.pop(node_id, None)
        if not self.keep_cache or (not new and old is None):
            self._df = None
            if self._words is not None or self._wait:
                self._words, self._wait = None, REBUILD_AFTER
            return
        if self._df is not None:
            df = self._df.setdefault(kind, Counter())
            if not new:
                for t in set(tokens(old)):
                    df[t] -= 1
            df.update(set(tokens(body)))
            if not new:
                for t in set(tokens(old)):
                    if not df[t]:
                        del df[t]
        if self._words is not None:
            if new:
                self._words.add(node_id, kind, body)
            else:
                self._words.replace(node_id, old, body)

    def _index(self) -> WordIndex | None:
        """The word index (built on demand), or None while the FTS5 path is the cheaper one."""
        if self._words is None:
            if self._wait:
                self._wait -= 1
                return None
            self._words = WordIndex.build(self._db.execute("SELECT id, body FROM nodes_fts"), self._kinds())
            self._counted, self._df = {}, None  # the index replaces them
        return self._words

    def content_key(self) -> tuple[int, int]:
        """Changes whenever the content seen through this view may have changed."""
        return (self.seen_epoch, self.seen_gen)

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
        if self._dim is None and (stored := self._read_dim()) is not None:
            self._dim = stored
            check_vector(v, stored)
        if self._dim is None:
            self._dim = int(v.shape[0])
            self._db.execute("INSERT OR REPLACE INTO meta VALUES ('dim', ?)", (str(self._dim),))
        self._db.execute(
            "INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)",
            (node_id, int(v.shape[0]), v.astype("<f4").tobytes()),
        )
        if self.keep_cache and self._matrix is not None and self._matrix[0]:
            self._vec_new[node_id] = self.fit(v).astype(np.float32)  # a copy, merged at the next read
        else:
            self._matrix = None
        self._masks = {}

    # ---------------------------------------------------------------- nodes
    def add_node(self, node: Node, vector: Vector | None = None, index_extra: str = "") -> Node:
        if not self.ns:
            _check_id(node.id)
        with self._fast():
            v = None if vector is None else check_vector(vector, self._dim)
            now = self._now()
            with self._change() as db:
                if db.execute("SELECT 1 FROM nodes WHERE id = ?", (node.id,)).fetchone():
                    raise DuplicateId(node.id)
                db.execute(
                    f"INSERT INTO nodes ({_NODE_COLS}, user) VALUES (?, 1, ?, ?, ?, ?, ?, ?, NULL, ?)",
                    (node.id, NodeKind(node.kind).value, node.label, node.text, node.lang,
                     _json(node.attrs), now, self.user),
                )  # fmt: skip
                body = _node_body(node.label, node.text, index_extra)
                db.execute("INSERT INTO nodes_fts (id, body) VALUES (?, ?)", (node.id, body))
                if v is not None:
                    self._put_vector(node.id, v)
                self._touch()
                kind = NodeKind(node.kind).value
                if self._kind_of is not None:
                    self._kind_of[node.id] = kind
                if self._ids is not None:
                    insort(self._ids, node.id)
                self._text_changed(node.id, kind, None, body, new=True)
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
            with self._change() as db:
                cur = self.get_node(node_id)
                if cur is None:
                    raise NotFound(node_id)
                new_label = cur.label if label is None else label
                new_text = cur.text if text is None else text
                new_attrs = cur.attrs if attrs is None else attrs
                self._node_cache.pop(node_id, None)
                old = self._old_body(node_id)
                db.execute(
                    "UPDATE nodes SET valid_to = ? WHERE id = ? AND valid_to IS NULL", (now, node_id)
                )
                db.execute(
                    f"INSERT INTO nodes ({_NODE_COLS}, user) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)",
                    (node_id, cur.version + 1, NodeKind(cur.kind).value, new_label, new_text,
                     cur.lang, _json(new_attrs), now, self.user),
                )  # fmt: skip
                body = _node_body(new_label, new_text)
                db.execute("DELETE FROM nodes_fts WHERE id = ?", (node_id,))
                db.execute("INSERT INTO nodes_fts (id, body) VALUES (?, ?)", (node_id, body))
                if v is not None:
                    self._put_vector(node_id, v)
                self._touch()
                self._text_changed(node_id, NodeKind(cur.kind).value, old, body, new=False)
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
            if self.keep_cache and not self.core.wdepth:
                if self._ids is None:
                    self._ids = sorted(self._kinds())
                key = self._kind_key(kinds)
                kind_of = self._kinds()
                return list(self._ids) if key is None else [i for i in self._ids if kind_of[i] in key]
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
            with self._change() as db:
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
            with self._change() as db:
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
    def set_length(self, length: int | None) -> None:
        """Search with the first `length` numbers of the vectors (None: all of them). The matrix
        of another length is replaced when it is next needed."""
        self.length = length

    def fit(self, vectors: np.ndarray) -> np.ndarray:
        """`vectors` of the stored size (one, or one per row) cut to the search length."""
        v = np.asarray(vectors, dtype=np.float32)
        return shorten(v, self.length) if self.length and v.shape[-1] == self._dim > self.length else v

    def stored_vector(self, node_id: str) -> Vector | None:
        with self._fast():
            row = self._db.execute(
                "SELECT v.vec FROM vectors v JOIN nodes n ON n.id = v.node_id "
                "AND n.valid_to IS NULL AND n.user = ? WHERE v.node_id = ?",
                (self.user, node_id),
            ).fetchone()
            return None if row is None else np.frombuffer(row[0], dtype="<f4").astype(np.float32)

    def get_vector(self, node_id: str) -> Vector | None:
        """The vector as searches use it (see set_length)."""
        with self._fast():
            if self._matrix is not None:
                ids, mat = self._vectors()
                n = _index_of(ids, node_id)
                if n is not None:
                    return mat[n].copy()
            v = self.stored_vector(node_id)
            return None if v is None else self.fit(v)

    def _vectors(self) -> tuple[list[str], np.ndarray]:
        if self._matrix is not None and self._matrix_length != self.length:
            self._matrix, self._vec_buf, self._masks = None, None, {}  # freed before the new one is built
        if self._matrix is None:
            length = self.length
            short = length if length and length < (self._dim or 0) else None
            cursor = self._db.execute(
                "SELECT v.node_id, v.vec FROM vectors v CROSS JOIN nodes n "  # CROSS JOIN: vectors scan in id order
                "ON n.id = v.node_id AND n.valid_to IS NULL AND n.user = ? ORDER BY v.node_id",
                (self.user,),
            )
            # shortened: row by row, so that the full vectors are not all held at once
            rows = [(r[0], r[1][: 4 * short]) for r in cursor] if short else cursor.fetchall()
            ids = [r[0] for r in rows]
            mat = (
                np.stack([np.frombuffer(r[1], dtype="<f4") for r in rows]).astype(np.float32)
                if rows
                else np.zeros((0, short or self._dim or 0), dtype=np.float32)
            )
            if rows and short:
                mat = shorten(mat, short)
            self._matrix, self._matrix_length = (ids, mat), length
            self._vec_new, self._vec_buf, self._vec_kinds = {}, None, None
        elif self._vec_new:
            self._merge_vectors()
        return self._matrix

    def _merge_vectors(self) -> None:
        """Put new and changed vectors into the matrix, rows staying in id order: ties and the
        float results of the product are then those of a freshly loaded matrix."""
        ids, mat = self._matrix
        pending, self._vec_new = self._vec_new, {}
        new = []
        for nid, v in pending.items():
            n = _index_of(ids, nid)
            if n is None:
                new.append(nid)
            else:
                mat[n] = v
        if not new:
            return
        new.sort()
        at = [bisect_left(ids, nid) for nid in new]
        size = len(ids) + len(new)
        buf = mat if self._vec_buf is None else self._vec_buf
        if buf.shape[0] < size:
            buf = np.empty((size + size // 8 + 64, mat.shape[1]), dtype=np.float32)
            buf[: len(ids)] = mat
        end = len(ids)
        for i in range(len(new) - 1, -1, -1):  # from the back, each row moves once
            p = at[i]
            buf[p + i + 1 : end + i + 1] = buf[p:end]
            buf[p + i] = pending[new[i]]
            end = p
        if self._vec_kinds is not None:
            kind_of = self._kinds()
            self._vec_kinds = np.insert(
                self._vec_kinds, at, [KIND_CODE.get(kind_of.get(nid), -1) for nid in new])
        for i in range(len(new) - 1, -1, -1):
            ids.insert(at[i], new[i])
        self._vec_buf, self._matrix = buf, (ids, buf[:size])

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
            q = check_vector(self.fit(vector), mat.shape[1])
            key = self._kind_key(kinds)
            if key not in self._masks:
                self._masks[key] = self._mask(ids, key)
            mask = self._masks[key]
            skip = [n for i in set(exclude) if (n := _index_of(ids, i)) is not None]
            if skip:
                mask = mask.copy()
                mask[skip] = False
            return top_k(ids, mat @ q, np.flatnonzero(mask), k)

    def scoring_view(self, kinds: Iterable[NodeKind] | None) -> tuple[list[str], np.ndarray, np.ndarray]:
        """(ids, matrix, rows of `kinds`) as `knn` reads them, for the compiled scoring. Call it
        inside `op()` and keep nothing past it."""
        ids, mat = self._vectors()
        key = self._kind_key(kinds)
        if key not in self._masks:
            self._masks[key] = self._mask(ids, key)
        return ids, mat, self._masks[key]

    def _mask(self, ids: list[str], key: frozenset[str] | None) -> np.ndarray:
        if key is None:
            return np.ones(len(ids), dtype=bool)
        if self._vec_kinds is None:
            kind_of = self._kinds()
            self._vec_kinds = np.array([KIND_CODE.get(kind_of.get(i), -1) for i in ids], dtype=np.int8)
        return np.isin(self._vec_kinds, [KIND_CODE[k] for k in key])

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
        """Ranks like InMemoryLTM: length-normalised tf-idf. FTS5 only
        selects the candidate rows; term counts come from re-tokenising their stored body with
        archive.casefold.tokens, so the numbers match the in-memory store whenever FTS5 and that
        tokenizer agree on word boundaries (plain words; `_` and similar differ). Only this
        user's current nodes count: statistics (N, df) never see other users."""
        with self._fast():
            key = self._kind_key(kinds)
            q = set(tokens(query))
            match = _fts_query(query)
            if k <= 0 or not q or match is None:
                return []
            if self.ram_index and (words := self._index()) is not None:
                return words.search(
                    q, k, key,
                    candidates=lambda: [r[0] for r in self._db.execute(
                        "SELECT id FROM nodes_fts WHERE nodes_fts MATCH ?", (match,))],
                )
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

    def doc_freq(self, term: str, kinds: Iterable[NodeKind] | None = None) -> tuple[int, int]:
        """(documents containing `term`, documents) among `kinds` (None = all); for PRF idf."""
        with self._fast():
            key = self._kind_key(kinds)
            if self.ram_index and (words := self._index()) is not None:
                return words.doc_freq(term, key)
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
                    (episode.id, index_text(episode.content)),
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
            if not ids:
                return
            c = self.core
            if c.wdepth:  # part of a transaction: kept or undone with it
                _insert_batches(c.db, [(self.user, now, reason.value, task_id, _pack_ids(ids))])
                return
            # a read writes nothing: the record waits for the next write, close, or a full batch
            c.pending_access.append([self.user, now, reason.value, task_id, ids, self.seen_gen])
            if len(c.pending_access) >= LOG_BATCH:
                c.flush(0.001)
                del c.pending_access[: max(0, len(c.pending_access) - LOG_CAP)]

    def access_history(self, node_id: str) -> list[AccessEvent]:
        with self._fast():
            if not self._exists(node_id):
                return []
            rows = self._db.execute(
                "SELECT at, reason, task_id FROM access_log WHERE node_id = ? ORDER BY at, seq", (node_id,)
            ).fetchall()
            seqs = [block * LOG_BLOCK + 1 + place for block, places in self._db.execute(
                "SELECT block, rows FROM access_index WHERE id = ?", (node_id,)) for place in places]
            row_of = {seq: (at, reason, task) for seq, at, reason, task in self._db.execute(
                "SELECT seq, at, reason, task_id FROM access_call WHERE user = ? AND seq IN "
                "(SELECT value FROM json_each(?))", (self.user, json.dumps(seqs)))} if seqs else {}
            logged = [(row_of[seq][0], seq) for seq in seqs if seq in row_of]
            needle = json.dumps(node_id, ensure_ascii=False).encode()
            for seq, at, reason, task, blob in self._db.execute(
                "SELECT seq, at, reason, task_id, ids FROM access_tail JOIN access_call USING (seq) WHERE user = ?",
                (self.user,),
            ):
                raw = zlib.decompress(blob)
                if needle in raw:  # cheap; the count below is exact
                    row_of[seq] = (at, reason, task)
                    logged += [(at, seq)] * json.loads(raw).count(node_id)
            found = [row_of[seq] for _, seq in sorted(logged)]
            born = self._db.execute("SELECT MIN(valid_from) FROM nodes WHERE id = ?", (node_id,)).fetchone()[0]
            for c in (self.core, *self.core.peers()):
                for user, at, reason, task, ids, _ in list(c.pending_access):
                    if user == self.user and at >= born:
                        found += [(at, reason, task)] * ids.count(node_id)
            if found:
                rows = sorted(rows + found, key=lambda r: r[0])  # stable: equal times keep their order
            return [AccessEvent(node_id, from_us(at), AccessReason(r), t) for at, r, t in rows]

    def _clean_log(self, db: sqlite3.Connection, gone: set[str], removed_nodes: bool) -> int:
        removed = _clean_rows(db, gone, removed_nodes)
        db.execute("DELETE FROM meta WHERE key = 'log_sweep'")
        return removed

    @contextmanager
    def one_log_scan(self, counts: dict[str, int]) -> Iterator[None]:
        """One transaction in which the purges go through the rows not yet indexed once, at its
        end, and not once each; the records removed there are added to `counts["access"]`."""
        with self._change() as db:
            c = self.core
            if c.log_gone is not None:  # the outer block does it
                yield
                return
            # asked before the block: its own purges set the mark too
            sweep = db.execute("SELECT 1 FROM meta WHERE key = 'log_sweep'").fetchone() is not None
            c.log_gone = gone = set()
            try:
                yield
                if gone:
                    counts["access"] += self._clean_log(db, gone, sweep)
            finally:  # an error rolls the transaction back, the purges with it
                c.log_gone = None

    def _sweep_log(self) -> None:
        """Another version removed nodes: take their ids out of the access rows."""
        try:
            with self.core.write(self) as db:
                self._clean_log(db, set(), True)
        except (LockTimeout, sqlite3.OperationalError):
            pass  # a busy or read-only file: at a later open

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
                born = None if node.valid_from is None else to_us(node.valid_from)  # an edit keeps id and version
                self.core.pending_dates.append((node.id, node.version, text, born))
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
            with self._change() as db:
                # nodes another version removed earlier: the whole log is cleaned below
                sweep = db.execute("SELECT 1 FROM meta WHERE key = 'log_sweep'").fetchone() is not None
                ids: list[str] = []
                for chunk, marks in self._chunks(want):
                    ids += [r[0] for r in db.execute(
                        f"SELECT DISTINCT id FROM nodes WHERE user = ? AND id IN ({marks})", [self.user, *chunk])]
                for chunk, marks in self._chunks(ids):
                    # counted and removed here: the trigger of the node rows would take them silently
                    out["access"] += db.execute(
                        f"SELECT COALESCE(SUM(length(rows)), 0) FROM access_index WHERE id IN ({marks})",
                        chunk).fetchone()[0]
                    db.execute(f"DELETE FROM access_index WHERE id IN ({marks})", chunk)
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
                for row in c.pending_access:
                    row[4] = [i for i in row[4] if i not in gone]
                c.pending_access[:] = [r for r in c.pending_access if r[4]]
                if ids or sweep:
                    if c.log_gone is None:
                        out["access"] += self._clean_log(db, gone, sweep)
                    else:
                        c.log_gone |= gone
                c.pending_dates[:] = [d for d in c.pending_dates if d[0] not in gone]
                out["nodes"] = len(ids)
                out["versions"] -= len(ids)
                out["episodes"] = self._purge_episodes_of(db, ids)
                if ids:
                    self._scrub()
                    self._touch()
                    self._forgot()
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
            with self._change() as db:
                ids = [r[0] for r in db.execute("SELECT DISTINCT id FROM nodes WHERE user = ?", (self.user,))]
                gone, records = set(ids), 0  # the user's rows go whole: counted, not rewritten first
                mine = "SELECT seq FROM access_call WHERE user = ?"
                for (blob,) in db.execute(f"SELECT ids FROM access_tail WHERE seq IN ({mine})", (self.user,)).fetchall():
                    records += sum(1 for i in _unpack_ids(blob) if i in gone)
                db.execute(f"DELETE FROM access_tail WHERE seq IN ({mine})", (self.user,))
                db.execute("DELETE FROM access_call WHERE user = ?", (self.user,))
                out = self.purge_nodes(ids)
                out["access"] += records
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
            with self._change() as db:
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
                self.core.pending_dates[:] = [d for d in self.core.pending_dates if d[0] != node_id]
                self._purge_episodes_of(db, [node_id])
                self._scrub()
                self._touch()
                self._forgot()
            return self.get_node(node_id)

    def reindex_node(self, node_id: str, vector: Vector, index_extra: str = "") -> None:
        """Replace the vector and text index entry of a node whose own text did not change (its
        index text did: the previous turn is part of it)."""
        with self._fast():
            v = check_vector(vector, self._dim)
            with self._change() as db:
                cur = self.get_node(node_id)
                if cur is None:
                    raise NotFound(node_id)
                old = self._old_body(node_id)
                body = _node_body(cur.label, cur.text, index_extra)
                db.execute("DELETE FROM nodes_fts WHERE id = ?", (node_id,))
                db.execute("INSERT INTO nodes_fts (id, body) VALUES (?, ?)", (node_id, body))
                self._put_vector(node_id, v)
                self._scrub()
                self._touch()
                if self.keep_cache:
                    self._text_changed(node_id, NodeKind(cur.kind).value, old, body, new=False)
                else:
                    self._invalidate()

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
            if not c.closed:
                self._reset_caches()  # a closed view keeps no copy: no removal would reach it
            c.refs -= 1
            if c.refs <= 0:
                c.flush(c.busy_s)
                c.finalizer.detach()
                c.closed = True
                try:
                    c.db.close()
                except sqlite3.Error:
                    pass

    # ---------------------------------------------------- packer reads (vB6)
    def cached_nodes(self, node_ids: Iterable[str]) -> tuple[dict, list[Node | None]]:
        """(where the packers keep their per-node work, the cached node objects of `node_ids`),
        missing ones read in one batch. The same object means an unchanged node. What is kept
        lives and dies with the read caches."""
        with self._fast():
            ids = list(node_ids)
            if any(i not in self._node_cache for i in ids):
                self.get_nodes(ids)
            cache = self._node_cache
            return self._packed, [cache.get(i) for i in ids]


class UserStore:
    """The store as one non-default user sees it. The file keeps that user's ids as
    "<user>\\x1f<id>", so the user's ids never meet another user's (the same session id can be used
    by two users) and a failed write never tells one user what another has. Every id that goes in
    gets the prefix, every id that comes out loses it; the rest is the user-filtered SQLiteLTM."""

    def __init__(self, raw: SQLiteLTM) -> None:
        raw.ns = True
        object.__setattr__(self, "_r", raw)
        object.__setattr__(self, "_pre", raw.user + SEP)
        object.__setattr__(self, "_n", len(raw.user) + 1)

    def __getattr__(self, name: str):
        return getattr(self._r, name)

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

    def stored_vector(self, node_id: str) -> Vector | None:
        return self._r.stored_vector(self._i(node_id))

    @property
    def length(self) -> int | None:
        return self._r.length

    def set_length(self, length: int | None) -> None:
        self._r.set_length(length)

    def fit(self, vectors: np.ndarray) -> np.ndarray:
        return self._r.fit(vectors)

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

    # packer reads (vB6): the cached objects keep the prefixed ids, they only mark versions
    def cached_nodes(self, node_ids: Iterable[str]) -> tuple[dict, list[Node | None]]:
        return self._r.cached_nodes([self._i(x) for x in node_ids])
