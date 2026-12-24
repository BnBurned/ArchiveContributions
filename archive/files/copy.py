"""Carrying files into a memory built by `reindex`: rows, originals (copied and re-keyed for the new
file), extracted text with vectors computed again by the new embedder, picture vectors."""

from __future__ import annotations

import numpy as np

from archive.files.store import FileRec, zero_and_unlink
from archive.shorten import shorten


def copy_files(src, dst, *, cut: bool = False) -> int:
    """`cut`: the stored text vectors are shortened, not computed again (archive/shorten.py)."""
    fs = src._fs()
    if fs is None:
        return 0
    users = sorted({r[0] for r in fs.db.execute("SELECT DISTINCT user FROM files")})
    n = 0
    for u in users:
        recs = fs.list(u)
        if not recs:
            continue
        dv = dst.for_user(u) if u != dst.user else dst
        dfs = dv._fs(create=True)
        emb = dv.system.embedder
        prepared = []
        for r in recs:
            rows = fs.chunks(u, r.fid)
            texts = [(t if proc == "ref" else f"{r.name.rsplit('.', 1)[0]}: {t}") for _, proc, _, t, _ in rows]
            vecs: list = [None] * len(rows)
            if cut:
                stored = dict(fs.db.execute("SELECT ord, vec FROM file_chunks WHERE user = ? AND fid = ?", (u, r.fid)))
                for i, row in enumerate(rows):
                    blob = stored.get(row[0])
                    if blob is not None and len(blob) >= 4 * emb.dim:
                        vecs[i] = shorten(np.frombuffer(blob, np.float32), emb.dim)
            todo = [i for i, v in enumerate(vecs) if v is None]
            for k in range(0, len(todo), 64):
                part = todo[k : k + 64]
                for i, v in zip(part, emb.embed([texts[i] for i in part]), strict=True):
                    vecs[i] = v
            prepared.append((r, rows, vecs))
        with dv._guard(), dfs.tx():
            for r, rows, vecs in prepared:
                blob, keep, tmp = None, r.keep, None
                if r.keep == "copy":
                    p = fs.blob_path(r.blob) if r.blob else None
                    if p is not None and p.is_file() and dfs.blob_dir is not None:
                        tmp, sha, _ = dfs.stage_copy(p, 1 << 62)
                        if sha != r.sha:
                            dfs.drop_stage(tmp)
                            tmp, keep = None, "none"
                        else:
                            blob = dfs.blob_key(u, sha)
                            dfs.publish(tmp, blob)
                    else:
                        keep = "none"
                new = FileRec(r.fid, u, r.name, r.kind, r.date, r.sid, r.after_num, r.size, r.sha, keep, blob,
                              r.src, r.note, r.speaker, dict(r.procs), dict(r.info), r.added, 0)
                dfs.insert(new)
                for (od, proc, loc, text, _), v in zip(rows, vecs, strict=True):
                    dfs.db.execute(
                        "INSERT INTO file_chunks (user, fid, ord, proc, locator, text, vec) VALUES (?,?,?,?,?,?,?)",
                        (u, r.fid, od, proc, loc, text, np.asarray(v, np.float32).tobytes()))
                for (model, dim, vec) in fs.db.execute("SELECT model, dim, vec FROM file_images WHERE user = ? AND fid = ?", (u, r.fid)):
                    dfs.db.execute("INSERT OR REPLACE INTO file_images VALUES (?,?,?,?,?)", (u, r.fid, model, dim, vec))
                n += 1
        _ = zero_and_unlink
    return n
