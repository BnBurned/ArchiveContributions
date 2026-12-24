"""Storage of files: tables, kept originals, search data. Standard library and numpy.

Tables (created by `ensure_schema`, in the memory file when the first file is added; an in-memory
memory keeps them in a private in-memory SQLite database):

  files        one row per file: the reference node (name, kind, date, user, session, size, SHA-256,
               where the original is, note, which processors ran, small facts)
  file_chunks  extracted text pieces (page, section, time span) with their text-embedder vector
  file_images  CLIP vectors of pictures, apart from every text vector
  file_trash   originals whose last reference was deleted and that still have to be unlinked
  file_meta    a secret for the names of kept originals, a change counter

The file segments are NOT nodes of the long-term graph: its text index statistics, graph spread
and speaker priors never see them, so the ordinary turns rank exactly as without files.

Originals (files_keep="copy") live at <dir>/<kk>/<key>, key = HMAC-SHA256(secret, user NUL sha):
a user's copies are shared among that user's files only, and the name reveals nothing across users.
Order that stays recoverable without a shared transaction: add = temp file, fsync, rename, then the
database commit (a leftover is an unreferenced file, swept on open); delete = database commit first
(the blob key goes to file_trash in the same transaction), then unlink (an interrupted unlink is
finished on open).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
import shutil
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from archive.shorten import shorten
from archive.casefold import fold, joined_pair, tokens


def fold_words(text: str) -> list[str]:
    return [fold(w) for w in text.split()]
from archive.errors import FileError, FileLimitError

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS files (
  fid TEXT NOT NULL, user TEXT NOT NULL DEFAULT '', name TEXT NOT NULL, kind TEXT NOT NULL,
  date TEXT NOT NULL, sid TEXT, after_num INTEGER NOT NULL DEFAULT -1, size INTEGER NOT NULL,
  sha TEXT NOT NULL, keep TEXT NOT NULL, blob TEXT, src TEXT, note TEXT NOT NULL DEFAULT '',
  speaker TEXT NOT NULL DEFAULT '', procs TEXT NOT NULL DEFAULT '{}', info TEXT NOT NULL DEFAULT '{}',
  added INTEGER NOT NULL, rev INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (user, fid))""",
    "CREATE INDEX IF NOT EXISTS files_sid ON files(user, sid)",
    "CREATE INDEX IF NOT EXISTS files_sha ON files(user, sha)",
    """CREATE TABLE IF NOT EXISTS file_chunks (
  cid INTEGER PRIMARY KEY, user TEXT NOT NULL, fid TEXT NOT NULL, ord INTEGER NOT NULL,
  proc TEXT NOT NULL, locator TEXT NOT NULL, text TEXT NOT NULL, vec BLOB)""",
    "CREATE INDEX IF NOT EXISTS file_chunks_f ON file_chunks(user, fid)",
    """CREATE TABLE IF NOT EXISTS file_images (
  user TEXT NOT NULL, fid TEXT NOT NULL, model TEXT NOT NULL, dim INTEGER NOT NULL, vec BLOB NOT NULL,
  PRIMARY KEY (user, fid))""",
    "CREATE TABLE IF NOT EXISTS file_trash (blob TEXT PRIMARY KEY)",
    "CREATE TABLE IF NOT EXISTS file_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
)
ORPHAN_AGE_S = 60.0  # an unreferenced original or temp file older than this is swept on open
COLS = ("fid, user, name, kind, date, sid, after_num, size, sha, keep, blob, src, note, speaker, procs, info, "
        "added, rev")
TEXT_PROCS = ("text", "ocr", "audio", "music", "ref")  # processors whose segments are text chunks


@dataclass
class FileRec:
    fid: str
    user: str
    name: str
    kind: str
    date: str
    sid: str | None
    after_num: int
    size: int
    sha: str
    keep: str
    blob: str | None
    src: str | None
    note: str
    speaker: str
    procs: dict[str, str]
    info: dict[str, Any]
    added: int
    rev: int

    @staticmethod
    def from_row(r: tuple) -> FileRec:
        return FileRec(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13],
                       json.loads(r[14]), json.loads(r[15]), r[16], r[17])

    def status(self) -> str:
        states = list(self.procs.values())
        if any(s in ("pending", "processing") for s in states):
            return "pending"
        live = [s for s in states if s != "n/a"]
        if not live:
            return "reference"
        ok = [s for s in live if s in ("done", "empty")]
        if len(ok) == len(live):
            return "ready"
        return "partial" if ok else "reference"


class _MemoryTx:
    """Transactions of a private in-memory database (SAVEPOINTs, re-entrant)."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db
        self.depth = 0
        self.lock = threading.RLock()

    @contextmanager
    def __call__(self) -> Iterator[sqlite3.Connection]:
        with self.lock:
            name = f"sp{self.depth}"
            self.depth += 1
            self.db.execute(f"SAVEPOINT {name}")
            try:
                yield self.db
            except BaseException:
                self.db.execute(f"ROLLBACK TO {name}")
                self.db.execute(f"RELEASE {name}")
                raise
            else:
                self.db.execute(f"RELEASE {name}")
            finally:
                self.depth -= 1


def zero_and_unlink(p: Path) -> bool:
    """Overwrite a file with zeros, then remove it. (Copy-on-write file systems may keep old
    blocks; see the notes.) Returns whether the file is gone."""
    try:
        if p.is_symlink():
            p.unlink()
            return True
        size = p.stat().st_size
        with open(p, "r+b") as f:
            left = size
            blk = b"\x00" * (1 << 20)
            while left > 0:
                f.write(blk[: min(left, len(blk))])
                left -= len(blk)
            f.flush()
            os.fsync(f.fileno())
    except FileNotFoundError:
        return True
    except OSError:
        pass
    try:
        p.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        return False
    return True


class FileStore:
    """The file tables of one memory file (all users) and its kept originals. The caller holds the
    memory's lock; `tx()` is the transaction of the memory file (or of the private database)."""

    def __init__(self, db: sqlite3.Connection, tx, blob_dir: Path | None, *, in_file: bool) -> None:
        self.db = db
        self.tx = tx
        self.blob_dir = blob_dir
        self.in_file = in_file  # tables live in the memory file (schema_version 3)
        self.orphan_age = float(os.environ.get("ARCHIVE_FILES_ORPHAN_AGE", ORPHAN_AGE_S))
        self._cache: dict[tuple[str, str], Any] = {}
        self._secret: bytes | None = None
        self._mem_gen = 0

    # ------------------------------------------------------------ schema
    def has_tables(self) -> bool:
        return self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='files'").fetchone() is not None

    def ensure_schema(self) -> None:
        """Create the tables (and, in the memory file, write schema_version 3) in the caller's
        transaction. vB4.1 refuses such a file: "schema_version 3 is newer than 2"."""
        if self.has_tables():
            return
        with self.tx() as db:
            for stmt in SCHEMA:
                db.execute(stmt)
            db.execute("INSERT OR IGNORE INTO file_meta VALUES ('secret', ?)", (secrets.token_hex(32),))
            db.execute("INSERT OR IGNORE INTO file_meta VALUES ('gen', '0')")
            if self.in_file:
                db.execute("UPDATE meta SET value = '3' WHERE key = 'schema_version' AND CAST(value AS INTEGER) < 3")

    def bump(self) -> None:
        self.db.execute("UPDATE file_meta SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT) WHERE key = 'gen'")

    def gen(self) -> str:
        r = self.db.execute("SELECT value FROM file_meta WHERE key = 'gen'").fetchone()
        return r[0] if r else "0"

    def secret(self) -> bytes:
        if self._secret is None:
            r = self.db.execute("SELECT value FROM file_meta WHERE key = 'secret'").fetchone()
            if r is None:
                raise FileError("file tables are missing")
            self._secret = bytes.fromhex(r[0])
        return self._secret

    def reset_caches(self) -> None:
        self._cache.clear()
        self._secret = None

    # ------------------------------------------------------------- blobs
    def blob_key(self, user: str, sha: str) -> str:
        return hmac.new(self.secret(), f"{user}\0{sha}".encode(), hashlib.sha256).hexdigest()

    def blob_path(self, key: str) -> Path | None:
        if self.blob_dir is None or not key or not all(c in "0123456789abcdef" for c in key):
            return None
        return self.blob_dir / key[:2] / key

    def _tmp_dir(self) -> Path:
        assert self.blob_dir is not None
        d = self.blob_dir / "tmp"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def prepare_dir(self) -> None:
        if self.blob_dir is None:
            return
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.blob_dir, 0o700)

    def hook(self, name: str) -> None:
        """Test seam: a callable in `crash_hook` may raise at a named point of an add or a delete."""
        h = getattr(self, "crash_hook", None)
        if h is not None:
            h(name)

    def stage_copy(self, src: str | Path, max_bytes: int, copy: bool = True) -> tuple[Path | None, str, int]:
        """Read `src` once: SHA-256 and size, and (when a directory exists) a private temp copy.
        Returns (temp path or None, sha256 hex, size). Refuses a file that grows past the limit while
        it is read. Nothing but the temp file is written."""
        h = hashlib.sha256()
        total = 0
        tmp: Path | None = None
        out = None
        try:
            if self.blob_dir is not None and copy:
                self.prepare_dir()
                tmp = self._tmp_dir() / f"{uuid.uuid4().hex}.part"
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                out = os.fdopen(fd, "wb")
            with open(src, "rb") as f:
                while chunk := f.read(1 << 20):
                    total += len(chunk)
                    if total > max_bytes:
                        raise FileLimitError(f"file is larger than the limit of {max_bytes} bytes (files_max_mb)")
                    h.update(chunk)
                    if out is not None:
                        out.write(chunk)
            if out is not None:
                out.flush()
                os.fsync(out.fileno())
                out.close()
                out = None
        except BaseException:
            if out is not None:
                out.close()
            if tmp is not None:
                zero_and_unlink(tmp)
            raise
        return tmp, h.hexdigest(), total

    def publish(self, tmp: Path, key: str) -> Path:
        """Move a staged copy to its content-addressed place (atomic rename; an existing blob of
        the same key is kept and the temp file removed)."""
        dest = self.blob_path(key)
        assert dest is not None
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(dest.parent, 0o700)
        if dest.exists():
            zero_and_unlink(tmp)
        else:
            os.replace(tmp, dest)
        return dest

    def drop_stage(self, tmp: Path | None) -> None:
        if tmp is not None:
            zero_and_unlink(tmp)

    def referenced_blobs(self) -> set[str]:
        return {r[0] for r in self.db.execute("SELECT DISTINCT blob FROM files WHERE blob IS NOT NULL")}

    def sweep(self) -> dict[str, int]:
        """On open: finish interrupted deletions (file_trash) and remove unreferenced originals
        and temp files older than `orphan_age`. Returns counts."""
        n = {"trash": 0, "orphans": 0, "temp": 0}
        if not self.has_tables():
            return n
        with self.tx() as db:
            used = self.referenced_blobs()
            trash = [r[0] for r in db.execute("SELECT blob FROM file_trash")]
            for key in trash:
                if key not in used:
                    p = self.blob_path(key)
                    if p is not None and p.exists() and not zero_and_unlink(p):
                        continue
                    n["trash"] += 1
                db.execute("DELETE FROM file_trash WHERE blob = ?", (key,))
        if self.blob_dir is not None and self.blob_dir.is_dir():
            now = time.time()
            for sub in sorted(self.blob_dir.iterdir()):
                if not sub.is_dir():
                    continue
                for p in sorted(sub.iterdir()):
                    try:
                        old = now - p.stat().st_mtime >= self.orphan_age
                    except OSError:
                        continue
                    if not old:
                        continue
                    if sub.name == "tmp":
                        if zero_and_unlink(p):
                            n["temp"] += 1
                    elif p.name not in used and zero_and_unlink(p):
                        n["orphans"] += 1
                if sub.name != "tmp" and not any(sub.iterdir()):
                    try:
                        sub.rmdir()
                    except OSError:
                        pass
        return n

    # --------------------------------------------------------------- rows
    def get(self, user: str, fid: str) -> FileRec | None:
        r = self.db.execute(f"SELECT {COLS} FROM files WHERE user = ? AND fid = ?", (user, fid)).fetchone()
        return None if r is None else FileRec.from_row(r)

    def list(self, user: str) -> list[FileRec]:
        cur = self.db.execute(f"SELECT {COLS} FROM files WHERE user = ? ORDER BY added, fid", (user,))
        return [FileRec.from_row(r) for r in cur.fetchall()]

    def of_session(self, user: str, sid: str) -> list[FileRec]:
        cur = self.db.execute(f"SELECT {COLS} FROM files WHERE user = ? AND sid = ? ORDER BY added, fid", (user, sid))
        return [FileRec.from_row(r) for r in cur.fetchall()]

    def new_id(self, user: str) -> str:
        while True:
            fid = "f" + uuid.uuid4().hex[:12]
            if self.get(user, fid) is None:
                return fid

    def insert(self, rec: FileRec) -> None:
        self.db.execute(
            f"INSERT INTO files ({COLS}) VALUES ({','.join('?' * 18)})",
            (rec.fid, rec.user, rec.name, rec.kind, rec.date, rec.sid, rec.after_num, rec.size, rec.sha, rec.keep,
             rec.blob, rec.src, rec.note, rec.speaker, json.dumps(rec.procs, ensure_ascii=False),
             json.dumps(rec.info, ensure_ascii=False), rec.added, rec.rev),
        )
        self.bump()

    def update(self, rec: FileRec) -> None:
        self.db.execute(
            "UPDATE files SET kind=?, procs=?, info=?, blob=?, src=?, keep=?, rev=rev+1 WHERE user=? AND fid=?",
            (rec.kind, json.dumps(rec.procs, ensure_ascii=False), json.dumps(rec.info, ensure_ascii=False),
             rec.blob, rec.src, rec.keep, rec.user, rec.fid),
        )
        self.bump()

    def sibling(self, user: str, sha: str, exclude: str = "") -> FileRec | None:
        """Another file of this user with the same content (its extracted results can be reused)."""
        for r in self.db.execute(f"SELECT {COLS} FROM files WHERE user = ? AND sha = ? AND fid != ? ORDER BY added", (user, sha, exclude)):
            return FileRec.from_row(r)
        return None

    # ------------------------------------------------------------- chunks
    def chunks(self, user: str, fid: str) -> list[tuple[int, str, str, str, bytes | None]]:
        return self.db.execute(
            "SELECT ord, proc, locator, text, vec FROM file_chunks WHERE user = ? AND fid = ? ORDER BY ord",
            (user, fid)).fetchall()

    def replace_chunks(self, user: str, fid: str, procs: Iterable[str], items: list[tuple[str, str, str, np.ndarray | None]]) -> None:
        """Replace the chunks of the given processors with `items` = (proc, locator, text, vector).
        New chunks are appended in `ord` order after the kept ones."""
        procs = list(procs)
        self.db.execute(f"DELETE FROM file_chunks WHERE user = ? AND fid = ? AND proc IN ({','.join('?' * len(procs))})",
                        (user, fid, *procs))
        nxt = self.db.execute("SELECT COALESCE(MAX(ord), -1) + 1 FROM file_chunks WHERE user = ? AND fid = ?",
                              (user, fid)).fetchone()[0]
        rows = []
        for k, (proc, loc, text, vec) in enumerate(items):
            rows.append((user, fid, nxt + k, proc, loc, text,
                         None if vec is None else np.asarray(vec, np.float32).tobytes()))
        self.db.executemany(
            "INSERT INTO file_chunks (user, fid, ord, proc, locator, text, vec) VALUES (?,?,?,?,?,?,?)", rows)
        self.bump()

    def set_image_vector(self, user: str, fid: str, model: str, vec: np.ndarray) -> None:
        v = np.asarray(vec, np.float32)
        self.db.execute("INSERT OR REPLACE INTO file_images VALUES (?,?,?,?,?)", (user, fid, model, len(v), v.tobytes()))
        self.bump()

    def copy_results(self, user: str, src_fid: str, dst_fid: str, procs: Iterable[str]) -> int:
        """Give `dst` the extracted chunks (and the picture vector) of `src` for the processors
        in `procs` (same content, so nothing is processed twice)."""
        procs = list(procs)
        rows = self.db.execute(
            f"SELECT proc, locator, text, vec FROM file_chunks WHERE user = ? AND fid = ? AND proc IN ({','.join('?' * len(procs))}) ORDER BY ord",
            (user, src_fid, *procs)).fetchall()
        nxt = self.db.execute("SELECT COALESCE(MAX(ord), -1) + 1 FROM file_chunks WHERE user = ? AND fid = ?",
                              (user, dst_fid)).fetchone()[0]
        self.db.executemany(
            "INSERT INTO file_chunks (user, fid, ord, proc, locator, text, vec) VALUES (?,?,?,?,?,?,?)",
            [(user, dst_fid, nxt + k, *r) for k, r in enumerate(rows)])
        if "photo" in procs:
            self.db.execute(
                "INSERT OR REPLACE INTO file_images SELECT user, ?, model, dim, vec FROM file_images WHERE user = ? AND fid = ?",
                (dst_fid, user, src_fid))
        self.bump()
        return len(rows)

    # ------------------------------------------------------------- delete
    def delete_files(self, user: str, fids: Iterable[str]) -> dict[str, int]:
        """Rows, chunks and picture vectors of the files; blobs that nothing references any more go
        to file_trash (unlinked by `finish_trash` after the commit). Caller holds the transaction."""
        fids = [f for f in dict.fromkeys(fids)]
        out = {"files": 0, "file_chunks": 0, "file_images": 0, "blobs": 0}
        if not fids or not self.has_tables():
            return out
        blobs: set[str] = set()
        for k in range(0, len(fids), 400):
            part = fids[k : k + 400]
            q = ",".join("?" * len(part))
            for (b,) in self.db.execute(f"SELECT blob FROM files WHERE user = ? AND fid IN ({q}) AND blob IS NOT NULL", (user, *part)):
                blobs.add(b)
            out["file_chunks"] += self.db.execute(f"DELETE FROM file_chunks WHERE user = ? AND fid IN ({q})", (user, *part)).rowcount
            out["file_images"] += self.db.execute(f"DELETE FROM file_images WHERE user = ? AND fid IN ({q})", (user, *part)).rowcount
            out["files"] += self.db.execute(f"DELETE FROM files WHERE user = ? AND fid IN ({q})", (user, *part)).rowcount
        left = self.referenced_blobs()
        for b in sorted(blobs - left):
            self.db.execute("INSERT OR IGNORE INTO file_trash VALUES (?)", (b,))
            out["blobs"] += 1
        self.bump()
        self.reset_caches_for(user)
        return out

    def delete_user(self, user: str) -> dict[str, int]:
        if not self.has_tables():
            return {"files": 0, "file_chunks": 0, "file_images": 0, "blobs": 0}
        fids = [r[0] for r in self.db.execute("SELECT fid FROM files WHERE user = ?", (user,))]
        out = self.delete_files(user, fids)
        self.db.execute("DELETE FROM file_chunks WHERE user = ?", (user,))
        self.db.execute("DELETE FROM file_images WHERE user = ?", (user,))
        return out

    def finish_trash(self) -> int:
        """Unlink what file_trash lists (after the commit that deleted the rows)."""
        if not self.has_tables():
            return 0
        n = 0
        with self.tx() as db:
            used = self.referenced_blobs()
            for (key,) in db.execute("SELECT blob FROM file_trash").fetchall():
                p = self.blob_path(key)
                if key in used:
                    pass
                elif p is not None and p.exists():
                    if not zero_and_unlink(p):
                        continue
                    n += 1
                db.execute("DELETE FROM file_trash WHERE blob = ?", (key,))
                if p is not None:
                    try:
                        p.parent.rmdir()
                    except OSError:
                        pass
        return n

    # ------------------------------------------------------------- search
    def reset_caches_for(self, user: str) -> None:
        for k in [k for k in self._cache if k[0] == user]:
            del self._cache[k]

    def text_index(self, user: str, size: int = 768) -> _TextIndex:
        """`size` below 768: the (longer) gemma vectors are cut to this many numbers."""
        gen = (self.gen(), size)
        hit = self._cache.get((user, "text"))
        if hit is not None and hit[0] == gen:
            return hit[1]
        self._cache.pop((user, "text"), None)
        idx = _TextIndex.build(self.db, user, size)
        self._cache[(user, "text")] = (gen, idx)
        return idx

    def image_index(self, user: str) -> tuple[list[str], np.ndarray | None, str]:
        gen = self.gen()
        hit = self._cache.get((user, "img"))
        if hit is not None and hit[0] == gen:
            return hit[1]
        rows = self.db.execute("SELECT fid, vec, model FROM file_images WHERE user = ? ORDER BY fid", (user,)).fetchall()
        fids = [r[0] for r in rows]
        mat = np.stack([np.frombuffer(r[1], np.float32) for r in rows]) if rows else None
        val = (fids, mat, rows[0][2] if rows else "")
        self._cache[(user, "img")] = (gen, val)
        return val

    def has_images(self, user: str) -> bool:
        return self.has_tables() and self.db.execute("SELECT 1 FROM file_images WHERE user = ? LIMIT 1", (user,)).fetchone() is not None


class _TextIndex:
    """Vectors and a word index (tf-idf) of one user's file chunks, built from the user's own rows only."""

    PRIOR_N = 50  # idf is computed as if the corpus had at least this many chunks (tiny corpora)
    PAIR_WEIGHT, COMMON_PAIR = 0.75, 0.05  # pairs of scripts without spaces (casefold.joined_pair)
    STOP = frozenset(fold_words(  # English; other languages have no list: their vectors carry the search
        "the a an is are was were be been am do does did of in on at to for from by with and or but not no what which who whom "
        "whose when where why how it its this that these those my me i you your we our they their he she his her about say said "
        "tell show find me please there here as if then than so can could would should will shall have has had"))

    def __init__(self) -> None:
        self.cids: list[int] = []
        self.fid: list[str] = []
        self.ord: list[int] = []
        self.proc: list[str] = []
        self.loc: list[str] = []
        self.text: list[str] = []
        self.matrix: np.ndarray | None = None  # (n, dim); rows without a vector are zero
        self.has_vec: np.ndarray = np.zeros(0, bool)
        self.post: dict[str, list[tuple[int, int]]] = {}

    @classmethod
    def build(cls, db: sqlite3.Connection, user: str, size: int = 768) -> _TextIndex:
        ix = cls()
        rows = db.execute(
            "SELECT cid, fid, ord, proc, locator, text, vec FROM file_chunks WHERE user = ? ORDER BY fid, ord",
            (user,)).fetchall()
        vecs: list[np.ndarray | None] = []
        for i, (cid, fid, od, proc, loc, text, vec) in enumerate(rows):
            ix.cids.append(cid)
            ix.fid.append(fid)
            ix.ord.append(od)
            ix.proc.append(proc)
            ix.loc.append(loc)
            ix.text.append(text)
            vecs.append(None if vec is None else np.frombuffer(vec, np.float32))
            toks = tokens(text)
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            for t, c in tf.items():
                ix.post.setdefault(t, []).append((i, c))
        dim = next((len(v) for v in vecs if v is not None), 0)
        if dim:
            ix.matrix = np.stack([v if v is not None and len(v) == dim else np.zeros(dim, np.float32) for v in vecs])
            ix.has_vec = np.array([v is not None and len(v) == dim for v in vecs])
            if size < 768 and size < dim:
                ix.matrix = shorten(ix.matrix, size)
        else:
            ix.has_vec = np.zeros(len(rows), bool)
        return ix

    def __len__(self) -> int:
        return len(self.cids)

    def keyword(self, query: str) -> np.ndarray:
        """tf-idf of every chunk: sum over the query's words in it of (1 + ln tf) * ln(1 + n / df).
        Not divided by the chunk length, so that one threshold means the same for any chunk."""
        n = len(self)
        out = np.zeros(n, np.float32)
        n_eff = max(n, self.PRIOR_N)
        for t in dict.fromkeys(tokens(query)):
            plist = self.post.get(t)
            if not plist or t in self.STOP:
                continue
            weight = 1.0
            if joined_pair(t):  # no word list reaches these: a frequent one is left out like a stop word
                if len(plist) > max(2, self.COMMON_PAIR * n):
                    continue
                weight = self.PAIR_WEIGHT  # overlapping pairs count one word more than once
            idf = weight * math.log(1.0 + n_eff / len(plist))
            for i, tf in plist:
                out[i] += idf * (1.0 + math.log(tf))
        return out
