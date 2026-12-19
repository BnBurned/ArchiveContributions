"""vB4.1 item 2: threads and processes."""
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(__file__))
import vb41_util as U  # noqa: E402
from archive.errors import LockTimeout  # noqa: E402

CFG = {"embedder": "hashing", "context_index": "prev"}


def _env():
    return dict(os.environ, PYTHONPATH=str(U.ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))


def test_eight_threads_read_write():
    for kind in ("file", "memory"):
        d = tempfile.mkdtemp()
        m = U.mk(None if kind == "memory" else d + "/a.db", config=CFG)
        base = U.turns(10, 3, 15)
        m.add_session("2023-05-01", base, sid="base")
        qs = U.questions(base)
        want = {q: m.recall(q) for q in qs}
        errors, outs = [], []

        def writer(k):
            try:
                for i in range(12):
                    m.add_session("2023-05-02", [("Ada", f"writer{k} marker{k}x{i} fresh words"), ("Can", "ok")], sid=f"w{k}-{i}")
                    m.add_turns(f"w{k}-{i}", [("Ada", f"extra{k}x{i}")])
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        def reader(k):
            try:
                for i in range(40):
                    q = qs[(k + i) % len(qs)]
                    r = m.recall(q)
                    assert isinstance(r, str) and r
                    outs.append((q, r))
                    assert m.recall(f"marker{k}x0") is not None
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        ts = [threading.Thread(target=writer, args=(k,)) for k in range(4)] + [threading.Thread(target=reader, args=(k,)) for k in range(4)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert not errors, errors[:2]
        assert len(m.sessions()) == 1 + 4 * 12
        st = m.system.store
        assert st.count_nodes() == (1 + 10) + 48 * (1 + 3)
        # after the writes, concurrent identical questions all give the single-thread answer
        solo = {q: m.recall(q) for q in qs}
        res = []
        ts = [threading.Thread(target=lambda: res.extend((q, m.recall(q)) for q in qs)) for _ in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert all(r == solo[q] for q, r in res) and len(res) == 32
        m.close()


def test_other_thread_can_use_memory():
    m = U.mk(tempfile.mkdtemp() + "/a.db", config=CFG)
    m.add_session("2023-05-01", U.turns(4, 1), sid="a")
    out = []
    t = threading.Thread(target=lambda: out.append(m.recall("cat")))
    t.start(); t.join()
    assert out and isinstance(out[0], str)
    m.close()


WRITER = r"""
import sys
from archive.vb41 import Archive
p, tag, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = Archive.open(p, config={"embedder": "hashing", "context_index": "prev"})
for i in range(n):
    m.add_turns("shared", [("Ada", f"{tag} wrote turn {i}")], date="2023-05-01")
m.close()
"""


def test_two_writing_processes_never_share_turn_ids():
    d = tempfile.mkdtemp()
    p = d + "/a.db"
    m = U.mk(p, config=CFG)
    m.add_session("2023-05-01", [("Ada", "seed turn")], sid="shared")
    procs = [subprocess.Popen([sys.executable, "-c", WRITER, p, tag, "30"], env=_env()) for tag in ("pa", "pb")]
    assert [x.wait(timeout=120) for x in procs] == [0, 0]
    m2 = U.mk(p, config=CFG)
    row = m2._row("shared")
    assert row["nums"] == list(range(61)), row["nums"][:10]
    st = m2.system.store
    assert st.count_nodes() == 62
    ids = [f"shared:{i:05d}" for i in range(61)]
    assert all(st.get_node(i) for i in ids)
    assert sum(1 for i in ids for e in st.edges_of(i, "out") if e.relation == "next") == 60
    # each writer's own turns stay in its order
    for tag in ("pa", "pb"):
        order = [int(t.split()[-1]) for _, t in row["turns"] if t.startswith(tag)]
        assert order == sorted(order) and len(order) == 30
    m.close(); m2.close()


def test_other_process_writes_are_seen_and_reads_do_not_invalidate():
    d = tempfile.mkdtemp()
    p = d + "/a.db"
    m = U.mk(p, config=CFG)
    m.add_session("2023-05-01", U.turns(6, 2), sid="a")
    m.recall("cat")  # caches are warm
    st = m.system.store
    resets = [0]
    orig = st._reset_caches

    def counting():
        resets[0] += 1
        return orig()

    st._reset_caches = counting
    # another process only reads (recall writes access records): no cache drop here
    code = ("from archive.vb41 import Archive\n"
            f"m = Archive.open({p!r}, config={{'embedder':'hashing','context_index':'prev'}})\n"
            "[m.recall(q) for q in ('cat', 'piano', 'lamp')]\nm.close()\n")
    subprocess.run([sys.executable, "-c", code], check=True, env=_env())
    for q in ("cat", "piano", "lamp", "river"):
        m.recall(q)
    assert resets[0] == 0, resets
    # another process adds a session: seen without reopening, caches dropped once
    code = ("from archive.vb41 import Archive\n"
            f"m = Archive.open({p!r}, config={{'embedder':'hashing','context_index':'prev'}})\n"
            "m.add_session('2023-06-01', [('Ada', 'I play the zxqpiano now')], sid='b')\nm.close()\n")
    subprocess.run([sys.executable, "-c", code], check=True, env=_env())
    assert "zxqpiano" in m.recall("zxqpiano")
    assert resets[0] == 1
    for _ in range(3):
        m.recall("zxqpiano")
    assert resets[0] == 1
    # a foreign delete is seen too
    code = ("from archive.vb41 import Archive\n"
            f"m = Archive.open({p!r}, config={{'embedder':'hashing','context_index':'prev'}})\n"
            "m.forget(sid='b')\nm.close()\n")
    subprocess.run([sys.executable, "-c", code], check=True, env=_env())
    assert "zxqpiano" not in m.recall("zxqpiano")
    m.close()


def test_lock_timeout_is_a_clear_error():
    d = tempfile.mkdtemp()
    p = d + "/a.db"
    m = U.mk(p, config=CFG, lock_timeout=0.4)
    m.add_session("2023-05-01", U.turns(3, 1), sid="a")
    other = sqlite3.connect(p, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    t0 = time.time()
    try:
        m.add_session("2023-05-02", U.turns(3, 2), sid="b")
        raise AssertionError("should time out")
    except LockTimeout as e:
        assert "locked by another process" in str(e) and "lock_timeout" in str(e)
    assert time.time() - t0 < 5
    assert m.recall("cat") is not None  # readers still work (WAL)
    other.execute("ROLLBACK")
    m.add_session("2023-05-02", U.turns(3, 2), sid="b")
    assert [s[0] for s in m.sessions()] == ["a", "b"]
    m.close(); other.close()


def test_thread_lock_timeout():
    m = U.mk(config=CFG, lock_timeout=0.3)
    hold = threading.Event(); go = threading.Event()

    def holder():
        with m._guard():
            hold.set(); go.wait(5)

    t = threading.Thread(target=holder); t.start(); hold.wait()
    try:
        m.recall("x")
        raise AssertionError
    except LockTimeout as e:
        assert "another thread" in str(e)
    go.set(); t.join()


def test_pragmas():
    m = U.mk(tempfile.mkdtemp() + "/a.db", config=CFG)
    db = m.system.store.db
    assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert db.execute("PRAGMA secure_delete").fetchone()[0] == 1
    assert db.execute("PRAGMA busy_timeout").fetchone()[0] >= 1000
    m.close()
