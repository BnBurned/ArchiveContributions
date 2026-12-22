"""vB4.1 item 1: atomic writes, add_turns, kill -9."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
import vb41_util as U  # noqa: E402
from archive.errors import DuplicateId, NotFound  # noqa: E402
from archive.vb3_aio import SettingError  # noqa: E402

CFGS = [{"embedder": "hashing"}, {"embedder": "hashing", "context_index": "prev"}]


def _state(mem):
    return U.dump(mem), mem.sessions()


def test_failure_injection_leaves_nothing():
    injected = [0]
    for path_kind in ("memory", "file"):
        for cfg in CFGS:
            for where in ("embed", "add_node", "add_edge", "put_row", "dates"):
                for nth in (1, 3, 9):
                    d = tempfile.mkdtemp()
                    mem = U.mk(None if path_kind == "memory" else d + "/a.db", config=cfg)
                    mem.add_session("2023-05-08", U.turns(3, 1), sid="keep")
                    before = _state(mem)
                    st = mem.system.store
                    cnt = [0]
                    orig = {}

                    def boom(fn):
                        def w(*a, **k):
                            cnt[0] += 1
                            if cnt[0] == nth:
                                raise RuntimeError("injected")
                            return fn(*a, **k)
                        return w

                    if where == "embed":
                        orig = (mem.system.embedder, "embed")
                        o = mem.system.embedder.embed
                        mem.system.embedder.embed = boom(o)
                        restore = lambda o=o: setattr(mem.system.embedder, "embed", o)  # noqa: E731
                    elif where == "add_node":
                        o = st.add_node
                        st.add_node = boom(o)
                        restore = lambda o=o: setattr(st, "add_node", o)  # noqa: E731
                    elif where == "add_edge":
                        o = st.add_edge
                        st.add_edge = boom(o)
                        restore = lambda o=o: setattr(st, "add_edge", o)  # noqa: E731
                    elif where == "put_row":
                        o = mem._put_row
                        mem._put_row = boom(o)
                        restore = lambda o=o: setattr(mem, "_put_row", o)  # noqa: E731
                    else:
                        o = st.set_dated
                        st.set_dated = boom(o)
                        restore = lambda o=o: setattr(st, "set_dated", o)  # noqa: E731
                    raised = False
                    try:
                        mem.add_session("2023-05-09", [("Can", "I bought a zxqbike yesterday."), ("Ada", "Nice!"), ("Can", "Red one.")], sid="new")
                    except RuntimeError:
                        raised = True
                    restore()
                    injected[0] += raised
                    if not raised:  # the injected call is beyond this session's calls: it just worked
                        continue
                    assert _state(mem) == before, (path_kind, cfg, where, nth)
                    assert "zxqbike" not in mem.recall("red zxqbike")
                    mem.add_session("2023-05-09", [("Can", "I bought a zxqbike yesterday.")], sid="new")  # id is free again
                    assert "zxqbike" in mem.recall("zxqbike")
                    mem.close()
                    if path_kind == "file":
                        m2 = U.mk(d + "/a.db", config=cfg)
                        assert [s[0] for s in m2.sessions()] == ["keep", "new"]
                        m2.close()
    assert injected[0] >= 30, injected


def test_add_turns_equals_one_shot():
    full = U.turns(9, 5, 40) + [("Ada", "long " * 700)]  # one turn is split into parts
    for kind in ("memory", "file"):
        for cfg in CFGS:
            d = tempfile.mkdtemp()
            a = U.mk(None if kind == "memory" else d + "/a.db", config=cfg)
            b = U.mk(None if kind == "memory" else d + "/b.db", config=cfg)
            a.add_session("2023-05-08", full, sid="s1")
            b.add_session("2023-05-08", full[:3], sid="s1")
            b.add_turns("s1", full[3:4])
            b.add_turns("s1", full[4:], date="2023-05-08")
            (na, ea, va), (nb, eb, vb) = U.dump(a), U.dump(b)
            assert na == nb and ea == eb and va == vb, (kind, cfg)
            assert a.sessions()[0][2] == b.sessions()[0][2]
            for q in U.questions(full) + ["long long long"]:
                assert a.recall(q) == b.recall(q)
                assert a.system.store.text_search(q, 5) == b.system.store.text_search(q, 5)
            a.close(); b.close()


def test_add_turns_rules():
    m = U.mk(config={"embedder": "hashing"})
    try:
        m.add_turns("nope", [("Ada", "hi")])
        raise AssertionError
    except SettingError as e:
        assert "date" in str(e)
    ids = m.add_turns("x", [("Ada", "hello there")], date="2023-01-01")
    assert ids == ["x:00000"]
    try:
        m.add_turns("x", [("Ada", "again")], date="2023-02-02")
        raise AssertionError
    except SettingError:
        pass
    assert m.add_turns("x", [("Ada", "  "), ("Ada", "second")]) == ["x:00001"]
    try:
        m.add_session("2023-01-01", [("Ada", "dup")], sid="x")
        raise AssertionError
    except DuplicateId:
        pass
    assert m.add_session("2023-01-01", [("Ada", "  ")]) == []


CHILD = r"""
import sys, time
from archive.vb41 import Archive
m = Archive.open(sys.argv[1], config={"embedder": "hashing", "context_index": "prev"})
print("go", flush=True)
i = 0
while True:
    m.add_session("2023-05-08", [("Ada", f"turn {i} {j} " + "word " * 30) for j in range(40)], sid=f"s{i}")
    i += 1
"""


def test_kill_9_during_write():
    for delay in (0.35, 0.6, 0.9, 1.3):
        d = tempfile.mkdtemp()
        p = d + "/a.db"
        env = dict(os.environ, PYTHONPATH=str(U.ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        proc = subprocess.Popen([sys.executable, "-c", CHILD, p], stdout=subprocess.PIPE, env=env)
        assert proc.stdout.readline().strip() == b"go"
        time.sleep(delay)
        proc.kill()
        proc.wait()
        m = U.mk(p, config={"embedder": "hashing", "context_index": "prev"})
        st = m.system.store
        sess = m.sessions()
        assert sess, "no session finished"
        for sid, _, tr in sess:
            assert len(tr) == 40
            ids = [f"{sid}:{j:05d}" for j in range(40)]
            assert all(st.get_node(i) is not None for i in ids)
            assert st.get_node(sid) is not None
            assert sum(1 for i in ids for e in st.edges_of(i, "out") if e.relation == "next") == 39
            assert all(st.get_vector(i) is not None for i in ids)
        # nodes of unfinished sessions: none
        known = {s[0] for s in sess}
        for nid in st.node_ids():
            assert nid.split(":")[0] in known, nid
        assert st.count_nodes() == len(sess) * 41
        m.add_session("2023-05-09", [("Ada", "fine after the crash")], sid="after")
        m.close()


def test_in_memory_edit_forget_rollback():
    m = U.mk(config={"embedder": "hashing", "context_index": "prev"})
    m.add_session("2023-05-08", U.turns(5, 2), sid="s")
    before = _state(m)
    o = m.system.embedder.embed
    n = [0]

    def bad(texts):
        n[0] += 1
        if n[0] == 1:
            raise RuntimeError("x")
        return o(texts)

    m.system.embedder.embed = bad
    for fn in (lambda: m.edit("s:00002", "changed text here"), lambda: m.forget(ids=["s:00001"])):
        n[0] = 0
        try:
            fn()
            raise AssertionError("should have raised")
        except RuntimeError:
            pass
        assert _state(m) == before
    m.system.embedder.embed = o
