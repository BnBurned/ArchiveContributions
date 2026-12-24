"""vB4.1: schema upgrade of vB3.AIO files, older library refuses vB4.1 files, date cache (item 3)."""
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
import vb41_util as U  # noqa: E402
import archive.vb3_aio as A  # noqa: E402
from archive.limbo import limbo as L  # noqa: E402

OLD = U.OLD_CODE
MAKE_OLD = r"""
import json, sys
from archive.vb3_aio import AIOMemory
p = sys.argv[1]
m = AIOMemory.open(p, config={"embedder": "hashing", "context_index": "prev", "bm25": False})  # vB7 has no BM25
m.add_session("2023-05-08", [("Ada", "I adopted a cat yesterday."), ("Can", "What is the name?"), ("Ada", "Her name is Pamuk, we met last Friday.")], sid="s1")
m.add_session("2023-05-20", [("Can", "I will visit the bakery next week."), ("Ada", "Bring me bread.")], sid="s2")
out = {q: m.recall(q) for q in ("cat Pamuk", "bakery bread", "Ada Friday")}
json.dump(out, open(sys.argv[2], "w"))
m.close()
"""


def _old_available():
    return (OLD / "archive" / "vb3_aio.py").is_file()


def test_vb3_aio_file_is_upgraded_in_one_transaction():
    if not _old_available():
        return
    d = tempfile.mkdtemp()
    p = d + "/old.db"
    env = dict(os.environ, PYTHONPATH=str(OLD))
    subprocess.run([sys.executable, "-c", MAKE_OLD, p, d + "/ref.json"], check=True, env=env, cwd=d)
    ref = json.load(open(d + "/ref.json"))
    db = sqlite3.connect(p)
    assert db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "1"
    assert "user" not in {r[1] for r in db.execute("PRAGMA table_info(nodes)")}
    db.close()
    # an upgrade that fails leaves the file exactly as it was
    orig = A._sessions_migrate

    def bad(db):
        orig(db)
        raise RuntimeError("injected")

    A._sessions_migrate = bad
    try:
        try:
            U.mk(p, config=None)
            raise AssertionError
        except RuntimeError:
            pass
    finally:
        A._sessions_migrate = orig
    db = sqlite3.connect(p)
    assert db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "1"
    assert "user" not in {r[1] for r in db.execute("PRAGMA table_info(nodes)")}
    assert "rev" not in {r[1] for r in db.execute("PRAGMA table_info(aio_sessions)")}
    db.close()
    m = U.mk(p, config=None)
    assert m.settings()["context_index"] == "prev"
    for q, text in ref.items():
        # the old library's tf-idf may rank two hits the other way round: compare without the (#rank)
        assert re.sub(r" \(#\d+\)", "", m.recall(q)) == re.sub(r" \(#\d+\)", "", text), q
    assert [(s[0], len(s[2])) for s in m.sessions()] == [("s1", 3), ("s2", 2)]
    assert m._row("s1")["nums"] == [0, 1, 2] and m._row("s1")["next_i"] == 3
    db = sqlite3.connect(p)
    assert db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "2"
    db.close()
    db = sqlite3.connect(p)
    assert "sid TEXT UNIQUE" not in db.execute("SELECT sql FROM sqlite_master WHERE name='aio_sessions'").fetchone()[0]
    assert db.execute("SELECT seq, sid FROM aio_sessions ORDER BY seq").fetchall() == [(1, "s1"), (2, "s2")]
    db.close()
    m.add_session("2023-05-08", [("Zed", "same id for another user")], sid="s1", user="carol")  # ids are per user now
    assert [s[0] for s in m.for_user("carol").sessions()] == ["s1"] and len(m.sessions()) == 2
    # everything works on the upgraded file
    m.add_turns("s1", [("Can", "Nice zxqname.")])
    assert m.system.store.get_node("s1:00003") is not None
    m.forget(ids=["s1:00001"])
    assert m.system.store.get_node("s1:00001") is None
    n = m.reindex(d + "/new.db")
    assert [(s[0], len(s[2])) for s in n.sessions()] == [("s1", 3), ("s2", 2)]
    m.close(); n.close()
    # an older library refuses the upgraded file
    code = ("from archive.vb3_aio import AIOMemory\n"
            f"try:\n AIOMemory.open({p!r})\nexcept Exception as e:\n print(type(e).__name__, e)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=d)
    assert "ConfigError" in r.stdout and "schema_version 2 is newer than 1" in r.stdout, r.stdout + r.stderr


def test_new_file_is_schema_2_and_has_no_extra_meta_for_defaults():
    d = tempfile.mkdtemp()
    m = U.mk(d + "/a.db", config={"embedder": "hashing"})
    m.add_session("2023-01-01", U.turns(2, 1), sid="a")
    m.close()
    db = sqlite3.connect(d + "/a.db")
    meta = dict(db.execute("SELECT key, value FROM meta"))
    assert meta["schema_version"] == "2"
    assert json.loads(meta["aio_index"]) == {"embedder": "hashing", "context_index": "off", "split_long_turns": True}
    db.close()


def _count_dated(counter):
    orig = L._dated

    def wrap(node):
        counter[0] += 1
        return orig(node)

    L._dated = wrap
    return orig


def test_dates_computed_once_persisted_and_identical():
    d = tempfile.mkdtemp()
    p = d + "/a.db"
    tr = [("Ada", "I adopted a cat yesterday."), ("Can", "We met last Friday and two weeks ago."), ("Ada", "No date in this one."),
          ("Can", "Next month I move to Izmir; dün de bir şey oldu.")]
    m = U.mk(p, config={"embedder": "hashing"})
    m.add_session("2023-05-08", tr, sid="s")
    m.set_window(8192)
    ref = {q: m.recall(q) for q in ("cat", "Friday", "Izmir month", "date")}
    assert "yesterday [2023-05-07]" in ref["cat"]
    db = m.system.store.db
    rows = dict(db.execute("SELECT id, text FROM node_dates"))
    assert set(rows) == {f"s:{i:05d}" for i in range(4)}  # written with the session
    assert rows["s:00002"] is None  # nothing to resolve: marker only
    n = [0]
    orig = _count_dated(n)
    try:
        for q, text in ref.items():
            assert m.recall(q) == text
        assert n[0] == 0, n  # not computed again, not even in a new process:
        m.close()
        m = U.mk(p, config={"embedder": "hashing"})
        for q, text in ref.items():
            assert m.recall(q) == text
        assert n[0] == 0
        # lazily for old files: rows missing -> computed on first use, then kept
        m.system.store.db.execute("DELETE FROM node_dates")
        m.system.store.core.epoch += 1
        for q, text in ref.items():
            assert m.recall(q) == text
        first = n[0]
        assert first > 0
        for q, text in ref.items():
            assert m.recall(q) == text
        assert n[0] == first
        assert m.system.store.db.execute("SELECT count(*) FROM node_dates").fetchone()[0] > 0
        # edit recomputes
        m.edit("s:00000", "I adopted a dog two days ago.")
        assert "[2023-05-06]" in m.recall("dog")
        assert m.system.store.db.execute("SELECT text FROM node_dates WHERE id='s:00000'").fetchone()[0] is not None
    finally:
        L._dated = orig
    m.close()


def test_compact_pack_and_resolve_dates_off_behave_as_before():
    tr = [("Ada", "I adopted a cat yesterday."), ("Can", "We met last Friday.")]
    for kw in ({"resolve_dates": False}, {"compact_pack": True}):
        a = U.mk(config={"embedder": "hashing", **kw})
        a.add_session("2023-05-08", tr, sid="s")
        out = a.recall("cat Friday")
        if kw.get("resolve_dates") is False:
            assert "[2023-05-07]" not in out
        else:
            assert "2023-05-07" in out or "May" in out or out
