"""The files layer of archive.vb7: documents, pictures, speech, music; and the conversion of old files.

    from archive.vb7 import Archive
    mem = Archive.open("brain.sqlite3", config="multimodal")
    mem.add_session("2026-09-14", [("Ada", "Here is my homework.")], sid="s1")
    fid = mem.add_file("homework.pdf", sid="s1", note="biology homework")      # kept, read locally, searchable
    print(mem.recall("What did the homework say about photosynthesis?", now="2026-12-19"))
    mem.files(); mem.file_status(fid); mem.file_path(fid); mem.process_pending()
    mem.forget(file=fid)

The files switches are in archive/vb3_aio.toml (block "Files"); everything is off by default and
then none of the file modules (archive/files/) is imported.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable
from datetime import date as _date
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from archive import shorten
from archive.errors import FileError, NotFound
from archive.vb3_aio import (
    BITS_KEY,
    DEFAULTS,
    EMBEDDERS,
    SIZE_KEY,
    AIOMemory,
    SettingError,
    _file_has_content,
    _layer,
    _undo_new_files,
    _validate,
    check_user,
    read_index_meta,
    resolve,
    uses_gemma,
)
from archive.ltm.memory_store import SEP

__all__ = ["Archive", "reindex_file"]

KIND_WORDS = {  # searchable words of a file's reference node (not rendered)
    "text": "text document txt md", "pdf": "document pdf", "docx": "document docx word",
    "image": "photo picture image", "audio": "audio music song recording voice",
    "music": "music song", "video": "video recording", "other": "file",
}
_KIND_OVERRIDE = {"photo": "image", "speech": "audio"}


def _has_file_tables(db) -> bool:
    try:
        return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='files'").fetchone() is not None
    except sqlite3.DatabaseError:
        return False


class Archive(AIOMemory):
    """The engine's memory with files. See the module doc."""

    # ------------------------------------------------------------------ open
    @classmethod
    def open(cls, path: str | None = None, *, files_dir: str | None = None, **kw: Any) -> Archive:
        """As AIOMemory.open; `files_dir`: where originals are kept (default `<path>.files`; an in-memory
        memory writes nothing to disk unless a directory is given)."""
        mem = cls._open(path, **kw)
        mem._family.files_dir = files_dir
        try:
            mem._boot_files()
            mem._start_cache_work()
        except BaseException:
            mem.close()
            raise
        return mem

    # ----------------------------------------------------------- file store
    def _files_tables(self) -> bool:
        fam = self._family
        fs = getattr(fam, "files", None)
        if fs is not None:
            return True
        if self.path is None:
            return False
        return _has_file_tables(self.system.store.db)

    def _fs(self, create: bool = False):
        """The FileStore of this memory file (created on first use; `create`: tables too)."""
        fam = self._family
        fs = getattr(fam, "files", None)
        if fs is None:
            if not create and not self._files_tables():
                return None
            from archive.files.store import FileStore, _MemoryTx

            root = fam.root or self
            if self.path is None:
                db = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
                tx, in_file = _MemoryTx(db), False
            else:
                db, in_file = root.system.store.db, True
                tx = lambda: root.system.store.tx()  # noqa: E731
            d = getattr(fam, "files_dir", None) or (f"{self.path}.files" if self.path else None)
            fs = FileStore(db, tx, None if d is None else Path(d), in_file=in_file)
            fam.files = fs
            fam.inflight = set()
            fam.cancel = False
            fam.pool = None
            fam.futures = []
        if create:
            fs.ensure_schema()
        return fs

    def _boot_files(self) -> None:
        """On open: finish interrupted deletions and sweep leftovers of an interrupted add."""
        if self.path is None or not self._files_tables():
            return
        fs = self._fs()
        with self._guard():
            fs.sweep()

    def _limits(self):
        from archive.files.limits import with_max_mb

        return with_max_mb(self._s["files_max_mb"])

    # ---------------------------------------------------------------- adding
    def add_file(self, path: str | Path, *, sid: str | None = None, date: Any = None, note: str = "",
                 speaker: str | None = None, user: str | None = None, background: bool = False,
                 kind: str | None = None) -> str:
        """Keep a file in the memory and return its id. With `sid` it belongs to that session (its
        date is the session's unless `date` is given) and sits between the neighbouring turns;
        without it `date` is required. The file is hashed, its original kept per `files_keep`, a
        reference node stored at once, and the switched-on processors run (in a background thread
        with `background=True`: poll `file_status`). `kind` overrides the audio decision
        ("audio" for speech, "music"). Errors: SettingError (files off, missing date),
        NotFound (unknown sid), FileError, FileLimitError."""
        if user is not None and check_user(user) != self.user:
            return self.for_user(user).add_file(path, sid=sid, date=date, note=note, speaker=speaker,
                                                background=background, kind=kind)
        s = self._s
        if not s["files"]:
            raise SettingError("files is off: turn it on with set(files=True) or open with config='documents' / 'multimodal'")
        from archive.files import base
        from archive.files.store import FileRec
        import time

        lim = self._limits()
        p = Path(path).expanduser()
        try:
            st = p.stat()
        except OSError as exc:
            raise FileError(f"cannot read {str(p)[:200]!r}: {exc.strerror or type(exc).__name__}") from exc
        import stat as _stat

        if not _stat.S_ISREG(st.st_mode):
            raise FileError(f"{str(p)[:200]!r} is not a regular file")
        base.check_size(p, lim)
        p = p.resolve()
        name = base.clean_name(p.name, lim.max_name_chars)
        note = base.clean_line(note or "", lim.max_note_chars)
        who = base.clean_line(speaker or "", 100)
        detected = base.detect_kind(p)
        pinned = False
        if kind is not None:
            kind = _KIND_OVERRIDE.get(kind, kind)
            if kind not in base.KINDS:
                raise SettingError(f"kind {kind!r} is not one of {list(base.KINDS)}")
            ok = kind == detected or {kind, detected} == {"audio", "music"} or (kind == "audio" and detected == "video")
            if not ok:
                raise FileError(f"kind {kind!r} does not fit this file (it looks like {detected!r})")
            pinned = kind in ("audio", "music")
            detected = kind
        day = self._file_date(sid, date)
        with self._guard():
            fs = self._fs(create=True)
        keep = s["files_keep"]
        info: dict[str, Any] = {}
        if pinned:
            info["kind_pinned"] = True
        has_dir = fs.blob_dir is not None
        if keep == "copy" and not has_dir:
            keep = "none"
            info["keep_note"] = "in-memory memory: files_dir not given, the original was not kept"
        tmp = None
        key = None
        try:
            tmp, sha, size = fs.stage_copy(p, lim.max_bytes, copy=(keep == "copy"))
            fs.hook("after_stage")
            from archive.files import service

            procs = service.initial_procs(detected, s)
            ref_text = " ".join(x for x in (name, KIND_WORDS.get(detected, ""), note, who) if x)
            vec = self.system.embedder.embed([ref_text])[0]
            with self._guard():
                with fs.tx():
                    row = None
                    after = -1
                    if sid is not None:
                        row = self._row(sid)
                        if row is None:
                            raise NotFound(f"session {sid!r} does not exist")
                        after = max(row["nums"], default=-1)
                    fid = fs.new_id(self.user)
                    blob = None
                    if keep == "copy":
                        key = fs.blob_key(self.user, sha)
                        fs.publish(tmp, key)
                        tmp = None
                        blob = key
                        fs.hook("after_publish")
                    rec = FileRec(fid, self.user, name, detected, day, sid, after, size, sha, keep, blob,
                                  str(p) if keep == "path" else None, note, who, procs, info, int(time.time()), 0)
                    fs.insert(rec)
                    self._reuse_results(fs, rec)
                    fs.replace_chunks(self.user, fid, ["ref"], [("ref", "", ref_text, vec)])
                    fs.update(rec)
                    fs.hook("before_commit")
        except BaseException:
            fs.drop_stage(tmp)
            if key is not None:
                p = fs.blob_path(key)
                if p is not None and p.exists() and key not in fs.referenced_blobs():
                    from archive.files.store import zero_and_unlink

                    zero_and_unlink(p)
            raise
        fs.hook("after_commit")
        if background:
            self._queue(fid, p)
        else:
            self._process_file(fid, source=p)
        return fid

    def _file_date(self, sid: str | None, date: Any) -> str:
        if date is None:
            if sid is None:
                raise SettingError("add_file: give date, or sid (the file then takes the date of its session)")
            with self._guard():
                row = self._row(sid)
            if row is None:
                raise NotFound(f"session {sid!r} does not exist")
            return str(row["date"])
        try:
            if isinstance(date, datetime):
                return date.isoformat()
            if isinstance(date, _date):
                return date.isoformat()
            if isinstance(date, str):
                datetime.fromisoformat(date)
                return date
        except ValueError:
            pass
        raise SettingError(f"add_file: date {date!r} is not a date (use an ISO text such as '2026-09-14')")

    def _reuse_results(self, fs, rec) -> None:
        """Same content already read for this user: copy its chunks instead of reading again."""
        sib = fs.sibling(rec.user, rec.sha, rec.fid)
        if sib is None:
            return
        done = [p for p, st in sib.procs.items() if st in ("done", "empty") and p in rec.procs and rec.procs[p] == "pending"]
        if not done:
            return
        fs.copy_results(rec.user, sib.fid, rec.fid, done)
        for p in done:
            rec.procs[p] = sib.procs[p]
        for k in ("pages", "encoding", "empty_pages", "parts", "scanned", "seconds", "languages", "tags"):
            if k in sib.info:
                rec.info[k] = sib.info[k]

    # ------------------------------------------------------------ processing
    def _original(self, rec) -> Path | None:
        """The kept original of a file if it is still usable, else None."""
        fs = self._fs()
        if rec.keep == "copy" and rec.blob:
            p = fs.blob_path(rec.blob)
            return p if p is not None and p.is_file() else None
        if rec.keep == "path" and rec.src:
            p = Path(rec.src)
            if p.is_file():
                import hashlib

                h = hashlib.sha256()
                with open(p, "rb") as f:
                    while chunk := f.read(1 << 20):
                        h.update(chunk)
                if h.hexdigest() == rec.sha:
                    return p
        return None

    def _process_file(self, fid: str, *, source: Path | None = None) -> bool:
        """Run the processors a file still needs. Reading happens outside the memory's lock; the
        results are committed in one transaction (and dropped if the file was deleted meanwhile)."""
        from archive.files import service

        fam = self._family
        fs = self._fs()
        if fs is None:
            return False
        with self._guard():
            rec = fs.get(self.user, fid)
            if rec is None or (self.user, fid) in fam.inflight:
                return False
            s = dict(self._s)
            todo = service.todo(rec, s)
            if not todo:
                return False
            path = self._original(rec) or source
            if path is None:
                return False
            fam.inflight.add((self.user, fid))
        try:
            lim = self._limits()
            res = service.run(rec, path, s, lim, lambda: bool(fam.cancel))
            items = []
            for proc, segs in res.segments.items():
                stem = rec.name.rsplit(".", 1)[0]
                items += [(proc, sg.locator, sg.text) for sg in segs]
            vecs = []
            if items:
                texts = [f"{rec.name.rsplit('.', 1)[0]}: {t}" for _, _, t in items]
                for k in range(0, len(texts), 64):
                    vecs += list(self.system.embedder.embed(texts[k : k + 64]))
            with self._guard():
                with fs.tx():
                    cur = fs.get(self.user, fid)
                    if cur is None or cur.sha != rec.sha:
                        return False
                    for proc in res.segments:
                        fs.replace_chunks(self.user, fid, [proc],
                                          [(pr, loc, tx, v) for (pr, loc, tx), v in zip(items, vecs, strict=True) if pr == proc])
                    cur.procs.update(res.states)
                    if res.kind:
                        cur.kind = res.kind
                    cur.info.update(res.info)
                    if res.warnings:
                        cur.info["warnings"] = res.warnings[:20]
                    if res.image_vec is not None:
                        from archive.files import photo

                        fs.set_image_vector(self.user, fid, photo.MODEL_ID, res.image_vec)
                    fs.update(cur)
            return True
        finally:
            with self._guard():
                fam.inflight.discard((self.user, fid))

    def _pool(self):
        fam = self._family
        if fam.pool is None:
            from concurrent.futures import ThreadPoolExecutor

            fam.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="archive-files")
        return fam.pool

    def _queue(self, fid: str, source: Path | None) -> None:
        fam = self._family
        fam.futures = [f for f in fam.futures if not f.done()]
        fam.futures.append(self._pool().submit(self._safe_process, fid, source))

    def _safe_process(self, fid: str, source) -> None:
        try:
            self._process_file(fid, source=source)
        except Exception:
            pass  # the file stays "pending"; process_pending() tries again

    def process_pending(self, *, retry_errors: bool = False) -> list[str]:
        """Process, in this thread, every file of this user that has a switched-on processor left
        to run and whose original is available. Returns the ids processed. `retry_errors` also
        runs again what failed with an error or a limit."""
        fs = self._fs()
        if fs is None:
            return []
        done = []
        with self._guard():
            recs = fs.list(self.user)
            if retry_errors:
                with fs.tx():
                    for r in recs:
                        for p, st in list(r.procs.items()):
                            if st.split(":", 1)[0] in ("error", "limit", "skipped"):
                                r.procs[p] = "pending"
                        fs.update(r)
        for r in recs:
            if self._process_file(r.fid):
                done.append(r.fid)
        return done

    def wait_files(self, timeout: float | None = None) -> bool:
        """Wait for background processing; True when it is all finished."""
        fam = self._family
        futs = list(getattr(fam, "futures", []))
        from concurrent.futures import wait

        d, nd = wait(futs, timeout=timeout)
        return not nd

    def _stop_files(self) -> None:
        fam = self._family
        if getattr(fam, "pool", None) is not None:
            fam.cancel = True
            fam.pool.shutdown(wait=True, cancel_futures=True)
            fam.pool = None
            fam.cancel = False

    # ------------------------------------------------------------- reading
    def files(self, user: str | None = None) -> list[dict[str, Any]]:
        """Every file of the user: id, name, kind, date, size, status, processors (state of each),
        session, note, speaker, original (whether the original is kept)."""
        if user is not None and check_user(user) != self.user:
            return self.for_user(user).files()
        fs = self._fs()
        if fs is None:
            return []
        with self._guard():
            return [self._describe(r) for r in fs.list(self.user)]

    def _describe(self, r) -> dict[str, Any]:
        return {"id": r.fid, "name": r.name, "kind": r.kind, "date": r.date, "size": r.size, "status": r.status(),
                "processors": dict(r.procs), "sid": r.sid, "note": r.note, "speaker": r.speaker,
                "keep": r.keep, "original": r.keep in ("copy", "path") and r.keep != "none",
                "queued": (self.user, r.fid) in getattr(self._family, "inflight", ())}

    def file_status(self, id: str) -> dict[str, Any]:
        """Status of one file (NotFound for an unknown id): the fields of `files()` plus warnings."""
        fs = self._fs()
        with self._guard():
            r = fs.get(self.user, id) if fs is not None else None
            if r is None:
                raise NotFound(f"file {id!r} does not exist")
            d = self._describe(r)
            d["warnings"] = list(r.info.get("warnings", []))
            d["info"] = {k: v for k, v in r.info.items() if k not in ("warnings", "scanned")}
            return d

    def file_path(self, id: str) -> str | None:
        """Path of the kept original, or None (files_keep="none", the original is gone, or in path
        mode the file changed). The copy is read-only data: do not write to it."""
        fs = self._fs()
        with self._guard():
            r = fs.get(self.user, id) if fs is not None else None
            if r is None:
                raise NotFound(f"file {id!r} does not exist")
            p = self._original(r)
            return None if p is None else str(p)

    # -------------------------------------------------------------- recall
    def recall(self, question: str, *, user: str | None = None, now: Any = None, since: Any = None,
               until: Any = None) -> str:
        """As AIOMemory.recall. With files on and file evidence for the question, the answer ends with the file
        pieces ("[file NAME, LOCATOR @ DATE] ..."); they take part of Limbo's budget (see the
        notes) and the ordinary evidence is packed into the rest. `now` (datetime, date or ISO
        text; default the present) resolves dates in the question: for files, and for date_search
        and no_match of vB4.3 (`since`, `until`: see AIOMemory.recall)."""
        if user is not None and check_user(user) != self.user:
            return self.for_user(user).recall(question, now=now, since=since, until=until)
        if not self._s["files"] or not self._files_tables():
            return super().recall(question, now=now, since=since, until=until)
        from archive.files import recall as R

        fs = self._fs()
        when = R.parse_now(now)
        with self._guard(snapshot=True):
            block = self._file_block(fs, question, when)
            cut = block.tokens if block else 0
            self.system.limbo_cut = cut
            ctx = None
            try:
                ctx = self._begin43(question, when, since, until)
                self._load(question if ctx is None else ctx.query)
                self._fit_note(ctx, block is not None)
            finally:
                self._end43(ctx)
                self.system.limbo_cut = 0
            main = self._finish43(ctx, self.last_limbo.render(), block is not None)
            if block is None:
                return main
            btext = block.text
            if self._s["updates"] != "off":  # file names and notes cannot imitate the note of vB4.3 part C
                from archive.updates import clean_text

                btext = clean_text(btext)
            return main + "\n" + btext if main else btext

    def _file_block(self, fs, question: str, when: datetime):
        from archive.context.budget import compute_budget
        from archive.files import recall as R

        photo_q = None
        if self._s["files_photo"]:
            from archive.files import photo

            photo_q = photo.embed_text
        search = R.FileSearch(fs, self.user, self.system.embedder, self.system.counter, self._level_settings(),
                              self._row,
                              self.system.limbo.compact_cfg is not None, photo_q)
        limbo = compute_budget(self.system.profile, 0).limbo_tokens
        return search.block(question, when, limbo)

    # --------------------------------------------------------------- delete
    def forget(self, *, sid: str | None = None, ids: Iterable[str] | None = None, text_match: str | None = None,
               user: str | None = None, dry_run: bool = False, vacuum: bool = False,
               file: str | Iterable[str] | None = None) -> dict[str, Any]:
        """As AIOMemory.forget, plus `file`: a file id (or a list). Selectors combine as a union, like the
        others. Deleting a session deletes its files; `user` alone deletes all that user's files.
        With `file` or another selector, `user` only says whose data is meant. `dry_run` with
        `file` alone or with `text_match` also reports what would go of the named files.
        Rows, text, vectors, the kept original and temp files are removed for good (zeroed, then
        unlinked). The result adds the counts files, file_chunks, file_images, blobs when the memory
        has files."""
        if file is None:
            return self._forget_core(sid, ids, text_match, user, dry_run, vacuum, [])
        fids = [file] if isinstance(file, str) else [str(f) for f in file]
        who = self.user if user is None else check_user(user)
        if who != self.user:
            return self.for_user(who).forget(sid=sid, ids=ids, text_match=text_match, dry_run=dry_run,
                                             vacuum=vacuum, file=fids)
        if sid is None and ids is None and text_match is None:
            return self._forget_files_only(fids, dry_run, vacuum)
        out = self._forget_core(sid, ids, text_match, None, dry_run, vacuum, fids)
        if dry_run:  # text_match preview (other selectors raise): add the named files
            with self._guard():
                out.update(self._count_files(fids))
        return out

    def _forget_core(self, sid, ids, text_match, user, dry_run, vacuum, fids) -> dict[str, Any]:
        with self._guard():
            self._pending_files = list(fids)
            try:
                out = super().forget(sid=sid, ids=ids, text_match=text_match, user=user, dry_run=dry_run, vacuum=vacuum)
            finally:
                self._pending_files = []
            fs = self._fs()
            if fs is not None and not dry_run:
                n = fs.finish_trash()
                out.setdefault("files", 0)
                out["blobs"] = max(out.get("blobs", 0), n)
            return out

    def _count_files(self, fids: list[str]) -> dict[str, int]:
        """What deleting these files of this user would remove (nothing is changed)."""
        out = dict.fromkeys(("unknown", "files", "file_chunks", "file_images", "blobs"), 0)
        fs = self._fs()
        known = set() if fs is None else {r.fid for r in fs.list(self.user)}
        fids = list(dict.fromkeys(fids))
        out["unknown"] = sum(1 for f in fids if f not in known)
        gone = {f for f in fids if f in known}
        if not gone:
            return out
        out["files"] = len(gone)
        for table, key in (("file_chunks", "file_chunks"), ("file_images", "file_images")):
            for f in gone:
                out[key] += fs.db.execute(f"SELECT COUNT(*) FROM {table} WHERE user = ? AND fid = ?",
                                          (self.user, f)).fetchone()[0]
        mine, kept = set(), set()
        for u, f, blob in fs.db.execute("SELECT user, fid, blob FROM files WHERE blob IS NOT NULL"):
            (mine if u == self.user and f in gone else kept).add(blob)
        out["blobs"] = len(mine - kept)
        return out

    def _forget_files_only(self, fids: list[str], dry_run: bool = False, vacuum: bool = False) -> dict[str, Any]:
        with self._guard():
            if dry_run:
                out = dict.fromkeys(("turns", "sessions", "nodes", "versions", "vectors", "edges", "access",
                                     "episodes", "dates"), 0)
                out.update(self._count_files(fids), dry_run=True)
                return out
            fs = self._fs()
            out = dict.fromkeys(("turns", "sessions", "nodes", "versions", "vectors", "edges", "access", "episodes", "dates", "unknown"), 0)
            if fs is None:
                out["unknown"] = len(fids)
                out.update(files=0, file_chunks=0, file_images=0, blobs=0)
                out["wal_truncated"] = self._finish_hard(vacuum)
                return out
            known = {r.fid for r in fs.list(self.user)}
            out["unknown"] = sum(1 for f in dict.fromkeys(fids) if f not in known)
            with fs.tx():
                out.update(fs.delete_files(self.user, [f for f in fids if f in known]))
                self._removed_text()
            fs.hook("after_delete_commit")
            n = fs.finish_trash()
            out["blobs"] = max(out["blobs"], n)
            out["wal_truncated"] = self._finish_hard(vacuum)
            return out

    _pending_files: list[str] = []

    def _removed_text(self) -> None:
        """File text went and maybe no node with it: whoever keeps a copy drops it."""
        forgot = getattr(self.system.store, "_forgot", None)
        if forgot is not None:
            forgot()

    def _forget_plan(self, sessions, others, out) -> None:
        super()._forget_plan(sessions, others, out)
        fs = self._fs()
        if fs is None:
            return
        gone = [sid for sid in sessions if self._row(sid) is None]
        fids = list(self._pending_files)
        for sid in gone:
            fids += [r.fid for r in fs.of_session(self.user, sid)]
        known = {r.fid for r in fs.list(self.user)}
        out["unknown"] += sum(1 for f in dict.fromkeys(self._pending_files) if f not in known)
        self._add(out, fs.delete_files(self.user, [f for f in dict.fromkeys(fids) if f in known]))

    def _forget_user(self, out) -> None:
        super()._forget_user(out)
        fs = self._fs()
        if fs is not None:
            self._add(out, fs.delete_user(self.user))
            self._removed_text()

    # ------------------------------------------------------------- lifecycle
    def close(self) -> None:
        if self._family.root is self:
            self._stop_files()
        super().close()

    def reindex(self, new_path: str | None, **overrides: Any):
        """As AIOMemory.reindex; the files (rows, originals, extracted text, picture vectors) go
        along. Text vectors are computed again with the new memory's embedder."""
        with self._guard():
            s = self._reindex_settings(new_path, overrides)
            with _undo_new_files(new_path):
                new = type(self).open(new_path, window=self.window, config=s, user=self.user,
                                      lock_timeout=self._family.lock_timeout)
                try:
                    cut = self._can_cut(new)
                    for u in self.users():
                        src = self.for_user(u)
                        dst = new.for_user(u) if u != new.user else new
                        for row in src._all_rows():
                            dst._create_from_row(row, **({"cache": src._cut_cache(dst, row)} if cut else {}))
                    if self._fs() is not None:
                        from archive.files.copy import copy_files

                        copy_files(self, new, **({"cut": True} if cut else {}))
                except BaseException:
                    new.close()
                    raise
            return new


# --------------------------------------------------------- conversion of a file
def _iso_date(date: str, sid: str) -> str:
    """The stored date of a session; vB2 files may hold other text around it."""
    try:
        datetime.fromisoformat(date)
        return date
    except ValueError:
        pass
    m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", date)
    if m:
        try:
            return _date(*map(int, m.groups())).isoformat()
        except ValueError:
            pass
    raise SettingError(f"reindex: session {sid!r} has the date {date!r}, which is not a date")


def _stored_rows(db: sqlite3.Connection) -> list[tuple[str, dict[str, Any]]]:
    """(user, session row) of every stored session, oldest first; any version of the table."""
    cols = {r[1] for r in db.execute("PRAGMA table_info(aio_sessions)")}
    if not cols:
        raise SettingError("reindex: the file has no stored sessions")
    pick = [c if c in cols else fallback for c, fallback in
            (("user", "''"), ("nums", "NULL"), ("next_i", "0"), ("rev", "0"))]
    out = []
    for sid, date, turns, user, nums, next_i, rev in db.execute(
        f"SELECT sid, date, turns, {', '.join(pick)} FROM aio_sessions ORDER BY seq"
    ):
        turns = json.loads(turns)
        nums = list(range(len(turns))) if nums is None else json.loads(nums)
        kept = [(n, tuple(t)) for n, t in zip(nums, turns, strict=True) if t[1] and str(t[1]).strip()]
        out.append((user, {"sid": sid, "date": _iso_date(date, sid), "turns": [t for _, t in kept],
                           "nums": [n for n, _ in kept], "next_i": max([next_i, *(n + 1 for n in nums)]),
                           "rev": rev}))
    return out


def _file_lookup(db: sqlite3.Connection, user: str):
    """lookup(node id) of shorten.node_cache, read from a memory file as it is."""
    prefix = user + SEP if user else ""

    def lookup(nid: str):
        r = db.execute(
            "SELECT n.label, n.text, v.vec FROM nodes n JOIN vectors v ON v.node_id = n.id "
            "WHERE n.id = ? AND n.user = ? AND n.valid_to IS NULL", (prefix + nid, user)).fetchone()
        return None if r is None else (r[0], r[1], np.frombuffer(r[2], dtype="<f4"))

    return lookup


def reindex_file(old_path: str | Path, new_path: str | Path, *, cls: type[Archive] = Archive, window: int = 8192,
                 config: Any = None, lock_timeout: float = 10.0, files_dir: str | Path | None = None,
                 **overrides: Any) -> Archive:
    """Build `new_path` from what `old_path` stores (sessions of every user with their dates and
    turn numbers, attached files) and return it open. The old file is only read and its embedder
    is never loaded, so a file made by an earlier version, with a removed embedder or without its
    model, converts too. The new memory keeps the old file's index settings where they still exist
    (else the defaults); `config` and keyword settings win. `files_dir`: where the old file's
    originals are (default `<old_path>.files`)."""
    old, new_path = Path(old_path), str(new_path)
    if not _file_has_content(str(old)):
        raise SettingError(f"reindex: {old} does not exist")
    if Path(new_path).resolve() == old.resolve():
        raise SettingError("reindex: the new file must differ from the current one")
    if _file_has_content(new_path):
        raise SettingError(f"reindex: {new_path} already exists; give a new file name")
    saved = read_index_meta(str(old))
    if saved is None:
        raise SettingError(f"{old} was not written by AIOMemory (no saved index settings)")
    keep: dict[str, Any] = {}
    if saved.get("base", "vB3") != "vB2":  # vB2's own index settings are not carried over
        keep = {k: saved[k] for k in ("context_index", "split_long_turns") if k in saved}
    if saved.get("embedder") in EMBEDDERS:
        keep["embedder"] = saved["embedder"]
        if saved["embedder"] == "gemma":
            keep[BITS_KEY] = saved.get(BITS_KEY, 32)
            keep[SIZE_KEY] = saved.get(SIZE_KEY, 768)
    given = {**_layer(config), **_validate(overrides)}
    s, _ = resolve(None, {**keep, **given})
    if not uses_gemma(s) and SIZE_KEY not in given:
        s[SIZE_KEY] = 768
    s["warm_start"] = "off"
    db = sqlite3.connect(old.absolute().as_uri() + "?mode=ro", uri=True, isolation_level=None,
                         timeout=lock_timeout)
    try:
        db.execute("BEGIN")  # one state of the file
        rows = _stored_rows(db)
        old_id = db.execute("SELECT value FROM meta WHERE key = 'embedder_id'").fetchone()
        fs = None
        if _has_file_tables(db):
            from archive.files.store import FileStore

            folder = Path(files_dir or f"{old}.files")
            kept = db.execute("SELECT COUNT(*) FROM files WHERE keep = 'copy'").fetchone()[0]
            if kept and not folder.is_dir():
                raise SettingError(f"reindex: the originals of {kept} file(s) are not in {folder}; give files_dir")
            fs = FileStore(db, None, folder, in_file=True)
        with _undo_new_files(new_path):
            new = cls.open(new_path, window=window, config=s, lock_timeout=lock_timeout)
            try:
                saved_text = {k: saved.get(k, DEFAULTS[k]) for k in shorten.SAME_TEXT}
                cut = (old_id is not None and saved.get("base", "vB3") != "vB2"  # vB2 embedded other text
                       and shorten.applies(old_id[0], new.system.embedder.embedder_id, saved_text, s))
                for user, row in rows:
                    dst = new.for_user(user) if user != new.user else new
                    known = {"cache": shorten.node_cache(dst, row, _file_lookup(db, user))} if cut else {}
                    dst._create_from_row(row, **known)
                if fs is not None:
                    from archive.files.copy import copy_files

                    copy_files(SimpleNamespace(_fs=lambda: fs), new, **({"cut": True} if cut else {}))
            except BaseException:
                new.close()
                raise
    finally:
        db.close()
    return new
