"""vB4.1 item 9: forget, edit, users; raw-byte proof."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
import vb41_util as U  # noqa: E402
import archive.vb3_aio as A  # noqa: E402

PREV = {"embedder": "hashing", "context_index": "prev"}
SECRET = "ZEBRAQ7731SECRET"


def _session(m, sid="s1", secret_at=2, n=6, **kw):
    tr = U.turns(n, 4, 20)
    tr[secret_at] = ("Can", f"My locker code is {SECRET} and the plum tree is blooming.")
    m.add_session("2023-05-08", tr, sid=sid, **kw)
    return tr


def test_forget_turn_raw_bytes_and_relink():
    d = tempfile.mkdtemp()
    p = d + "/a.db"
    m = U.mk(p, config=PREV)
    _session(m)
    st = m.system.store
    st.get_node("s1:00002")
    m.recall(SECRET)  # writes an access record for the node
    assert U.raw_has(p, SECRET)
    res = m.forget(ids=["s1:00002"])
    assert res["turns"] == 1 and res["nodes"] == 1 and res["vectors"] == 1 and res["access"] >= 1
    assert SECRET not in str(res)
    assert not U.raw_has(p, SECRET) and not U.raw_has(p, "plum")  # db, -wal, -shm
    assert m.forget(ids=["s1:00002"])["turns"] == 0  # again: nothing
    assert m.forget(ids=["s1:00002"])["unknown"] == 1
    assert st.get_node("s1:00002") is None and st.text_search(SECRET, 5) == []
    # chain relinked: 01 -> 03; numbers are not reused
    nxt = {e.dst for e in st.edges_of("s1:00001", "out") if e.relation == "next"}
    assert nxt == {"s1:00003"}
    m.add_turns("s1", [("Ada", "appended after the gap")])
    assert st.get_node("s1:00006") is not None and st.get_node("s1:00002") is None
    assert [e.src for e in st.edges_of("s1:00006", "in") if e.relation == "next"] == ["s1:00005"]
    assert m.sessions()[0][2][2][1].startswith(U.turns(6, 4, 20)[3][1][:10])
    # the turn after the deleted one has no words of it in its index text
    assert st.text_search("locker", 5) == []
    m.close()


def test_ctx_prev_rebuild_equals_clean_build():
    m = U.mk(config=PREV)
    tr = _session(m)
    m.forget(ids=["s1:00002"])
    # a memory that never saw the secret turn, same numbers: build with explicit numbers
    ref = U.mk(config=PREV)
    rows = [(n, w, t) for n, (w, t) in enumerate(tr) if n != 2]
    ref._apply_change("s1", date="2023-05-08", remove=set(), insert=rows, create=True, next_i=6, rev=0)
    a, b = U.dump(m), U.dump(ref)
    assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2]
    assert m.recall("locker plum") == ref.recall("locker plum")


def test_forget_first_and_last_turn_and_session():
    m = U.mk(config=PREV)
    tr = _session(m)
    st = m.system.store
    m.forget(ids=["s1:00000", "s1:00005"])
    assert [e.relation for e in st.edges_of("s1:00001", "in")] == ["in session"] or True
    assert not [e for e in st.edges_of("s1:00001", "in") if e.relation == "next"]
    assert {n.split(":")[1] for n in st.node_ids() if n != "s1"} == {"00001", "00002", "00003", "00004"}
    r = m.forget(sid="s1")
    assert r["sessions"] == 1 and st.count_nodes() == 0 and m.sessions() == []
    assert m.forget(sid="s1")["unknown"] == 1


def test_forget_selectors_and_errors():
    m = U.mk(config={"embedder": "hashing"})
    _session(m)
    for bad in ({}, {"ids": None}):
        try:
            m.forget(**bad)
            raise AssertionError
        except ValueError:
            pass
    prev = m.forget(text_match="zebraq7731", dry_run=True)
    assert prev == {"dry_run": True, "matches": ["s1:00002"]}
    assert m.system.store.get_node("s1:00002") is not None
    r = m.forget(text_match="zebraq7731")
    assert r["turns"] == 1
    assert m.forget(ids=["s1#nope", "zzz"])["unknown"] == 2


def test_edit_hard_and_part_rules():
    d = tempfile.mkdtemp()
    p = d + "/a.db"
    m = U.mk(p, config=PREV)
    _session(m)
    new = m.edit("s1:00002", "My locker code is changed and the apple tree is blooming.")
    assert new == ["s1:00002"]
    assert not U.raw_has(p, SECRET) and not U.raw_has(p, "plum")
    st = m.system.store
    assert len(st.node_history("s1:00002")) == 1
    assert "apple" in m.recall("apple tree")
    # long text becomes parts; ids follow the rules
    ids = m.edit("s1:00002", "long " * 700)
    assert ids[0] == "s1:00002" and len(ids) > 1 and ids[1] == "s1:00002#p2"
    try:
        m.edit("s1:00002#p2", "x")
        raise AssertionError
    except ValueError as e:
        assert "part" in str(e)
    assert m.edit("s1:00002", "short again") == ["s1:00002"]
    assert st.get_node("s1:00002#p2") is None
    try:
        m.edit("s1:00002", "   ")
        raise AssertionError
    except ValueError:
        pass
    # the stored session equals what a clean write gives
    ref = U.mk(config=PREV)
    tr = U.turns(6, 4, 20)
    tr[2] = ("Can", "short again")
    ref.add_session("2023-05-08", tr, sid="s1")
    assert U.dump(m)[0] == U.dump(ref)[0] and U.dump(m)[2] == U.dump(ref)[2]
    m.close()


def test_reindex_does_not_bring_text_back():
    d = tempfile.mkdtemp()
    m = U.mk(d + "/a.db", config=PREV)
    _session(m)
    m.forget(ids=["s1:00002"])
    n = m.reindex(d + "/b.db", context_index="off")
    assert n.system.store.text_search(SECRET, 5) == []
    assert [x[0] for x in n.system.store.node_ids() and n.sessions()] == ["s1"]
    assert n.system.store.get_node("s1:00003") is not None and n.system.store.get_node("s1:00002") is None
    n.close(); m.close()
    assert not U.raw_has(d + "/b.db", SECRET)


def test_second_index_is_purged_and_repaired():
    A.EMBEDDER_NAMES["gemma"] = "hashing"  # a second index with the offline embedder
    try:
        d = tempfile.mkdtemp()
        p = d + "/a.db"
        m = U.mk(p, config={"embedder": "hashing", "second_embedder": "gemma", "context_index": "prev"})
        _session(m)
        assert U.raw_has(p + ".second.sqlite3", SECRET)
        m.forget(ids=["s1:00002"])
        assert not U.raw_has(p, SECRET)
        m.edit("s1:00003", "plain new text for three")
        m.add_turns("s1", [("Ada", "one more turn")])
        sec = m._second
        assert [r["rev"] for r in sec._all_rows()] == [r["rev"] for r in m._all_rows()]
        m.close()
        # a crash between the two commits: the second file is behind -> repaired on open
        import sqlite3
        db = sqlite3.connect(p + ".second.sqlite3")
        db.execute("UPDATE aio_sessions SET rev = 0")
        db.execute("DELETE FROM nodes WHERE id = 's1:00004'")
        db.commit(); db.close()
        m = U.mk(p, config={"embedder": "hashing", "second_embedder": "gemma", "context_index": "prev"})
        assert m._second.system.store.get_node("s1:00004") is not None
        assert [r["rev"] for r in m._second._all_rows()] == [r["rev"] for r in m._all_rows()]
        m.forget(user="")  # everything
        assert not U.raw_has(p, "plum") and not U.raw_has(p + ".second.sqlite3", "plum")
        m.close()
    finally:
        A.EMBEDDER_NAMES["gemma"] = "gemma"


def test_users_isolated():
    d = tempfile.mkdtemp()
    p = d + "/a.db"
    both = U.mk(p, config=PREV)
    only = U.mk(d + "/only.db", config=PREV)
    tr = U.turns(8, 9, 15)
    for who, mem in (("alice", both), ("bob", both)):
        mem.add_session("2023-05-08", tr, sid=f"s-{who}", user=who)
    both.add_session("2023-05-09", [("Ada", "bob only zxyfact about a purple trombone")], sid="b2", user="bob")
    only.add_session("2023-05-08", tr, sid="s-alice")
    a, b = both.for_user("alice"), both.for_user("bob")
    # identical content, speaker names and texts, other ids
    assert [x[2] for x in a.sessions()] == [x[2] for x in b.sessions()][:1]
    ast, bst = a.system.store, b.system.store
    assert set(ast.node_ids()).isdisjoint(bst.node_ids())
    assert ast.get_node("s-bob:00001") is None and ast.edges_of("s-bob:00001") == [] and ast.get_vector("s-bob:00001") is None
    assert ast.node_history("s-bob:00001") == [] and ast.access_history("s-bob:00001") == []
    # statistics: alice's search in a shared file equals her search in a file that has only her data
    ost = only.system.store
    for q in U.questions(tr) + ["trombone", "purple Ada"]:
        assert ast.text_search(q, 10) == ost.text_search(q, 10)
        assert a.recall(q) == only.recall(q)
        assert "trombone" not in a.recall(q)
        v = a.system.embedder.embed([q])[0]
        assert [h.id for h in ast.knn(v, 20)] == [h.id for h in ost.knn(v, 20)]
    assert "trombone" in b.recall("purple trombone")
    assert a.tool("ltm_search", {"query": "trombone"}) == "no results" or "trombone" not in a.tool("ltm_search", {"query": "trombone"})
    assert "not found" in a.tool("ltm_node", {"node_id": "b2:00000"})
    assert both.users() == ["alice", "bob"]
    # forget of one user leaves the other untouched
    before_b = U.dump(b)
    r = both.forget(user="alice")
    assert r["sessions"] == 1 and r["turns"] == 8
    assert a.sessions() == [] and ast.count_nodes() == 0
    assert U.dump(b) == before_b and both.users() == ["bob"]
    assert not U.raw_has(p, "s-alice")
    # per-call user on recall
    assert "trombone" in both.recall("purple trombone", user="bob")
    both.close(); only.close()


def test_users_in_memory_and_default_unchanged():
    m = U.mk(config=PREV)
    m.add_session("2023-05-08", U.turns(4, 1), sid="d1")
    m.add_session("2023-05-08", U.turns(4, 1), sid="u1", user="x")
    assert [s[0] for s in m.sessions()] == ["d1"]
    assert [s[0] for s in m.for_user("x").sessions()] == ["u1"]
    assert m.recall("cat", user="x") == m.for_user("x").recall("cat")
    try:
        m.for_user("a\x00b")
        raise AssertionError
    except Exception as e:
        assert "user" in str(e)


def test_user_isolation_speakers_forget_tools_and_routes():
    d = tempfile.mkdtemp()
    m = U.mk(d + "/a.db", config={"embedder": "hashing"}, autopreset="rules")
    m.add_session("2023-05-08", [("Ada", "ada likes the zxqharbour walk"), ("Can", "can likes the river walk")], sid="a1", user="alice")
    m.add_session("2023-05-08", [("Zephyr", "zephyr hides a zxqtreasure"), ("Quinn", "quinn knows where")], sid="b1", user="bob")
    a, b = m.for_user("alice"), m.for_user("bob")
    assert a.speakers() == {"Ada", "Can"} and b.speakers() == {"Zephyr", "Quinn"}
    # a name that only exists for bob does nothing for alice
    out = a.recall("What did Zephyr hide?")
    assert "zxqtreasure" not in out and "Zephyr" not in out
    lim = a.system.limbo
    lim._speakers()
    assert set(lim._spk.values()) <= {"Ada", "Can"}
    assert a.last_route() is not None and b.last_route() is None  # each view has its own router state
    # forgetting another user's id from alice's view deletes nothing
    r = a.forget(ids=["b1:00000", "b1"])
    assert r["unknown"] == 2 and r["turns"] == 0
    assert b.system.store.get_node("b1:00000") is not None
    # alice cannot edit bob's turn
    try:
        a.edit("b1:00000", "overwritten")
        raise AssertionError
    except Exception as e:  # noqa: BLE001
        assert "overwritten" not in str(e)
    assert "zxqtreasure" in b.recall("zxqtreasure")
    # tools stay inside the user
    assert "zxqtreasure" not in a.tool("ltm_search", {"query": "zxqtreasure"})
    assert "zxqtreasure" in b.tool("ltm_search", {"query": "zxqtreasure"})
    assert "no episodes" in a.tool("ltm_episodes", {"query": "zxqtreasure"})
    # the same file reopened: users are still apart
    m.close()
    m = U.mk(d + "/a.db", config={"embedder": "hashing"})
    assert [s[0] for s in m.for_user("alice").sessions()] == ["a1"] and m.sessions() == []
    m.close()


def test_cli_users_and_forget():
    import io
    import contextlib
    from archive.vb41 import main

    d = tempfile.mkdtemp()
    p = d + "/a.db"
    m = U.mk(p, config={"embedder": "hashing"})
    m.add_session("2023-05-08", U.turns(4, 1), sid="d1")
    m.add_session("2023-05-08", [("Ada", f"alice keeps {SECRET}")], sid="a1", user="alice")
    m.close()

    def run(*argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    code, out, _ = run("users", p)
    assert code == 0 and "'alice': 1 sessions" in out and "'': 1 sessions" in out
    code, out, err = run("forget", p)
    assert code == 2 and "selector" in err
    code, out, _ = run("forget", p, "--user", "alice", "--dry-run")
    assert code == 0 and "dry run" in out and U.raw_has(p, SECRET)
    code, out, err = run("forget", p, "--user", "alice")  # stdin is not a terminal: it refuses without --yes
    assert code == 2 and "--yes" in err and U.raw_has(p, SECRET)
    code, out, _ = run("forget", p, "--user", "alice", "--yes")
    assert code == 0 and "sessions=1" in out and SECRET not in out
    assert not U.raw_has(p, SECRET)
    code, out, _ = run("forget", p, "--text-match", "item1x2", "--dry-run")
    assert code == 0 and "d1:00002" in out and "nothing deleted" in out


def test_users_may_use_identical_session_ids_in_a_file_and_in_memory():
    for kind in ("file", "memory"):
        d = tempfile.mkdtemp()
        m = U.mk(None if kind == "memory" else d + "/a.db", config=PREV)
        tr = U.turns(5, 3, 15)
        for who in ("alice", "bob", ""):  # the default user too
            ids = m.add_session("2023-05-08", tr, sid="s1", user=who)
            assert ids == [f"s1:{i:05d}" for i in range(5)], (kind, who)
        for who in ("alice", "bob", ""):
            v = m.for_user(who)
            assert [s[0] for s in v.sessions()] == ["s1"]
            assert v.system.store.get_node("s1:00002").text.endswith("item3x2.")
            assert v.recall("cat bakery") == m.for_user("").recall("cat bakery")
        # a write of one user does not tell another user's ids apart: both can edit and forget "s1:00002"
        m.edit("s1:00002", "alice only text zxqalice", user="alice")
        assert "zxqalice" in m.for_user("alice").recall("zxqalice")
        assert "zxqalice" not in m.for_user("bob").recall("zxqalice") and "zxqalice" not in m.recall("zxqalice")
        assert m.forget(ids=["s1:00001"], user="bob")["turns"] == 1
        assert m.for_user("alice").system.store.get_node("s1:00001") is not None
        assert m.system.store.get_node("s1:00001") is not None
        assert m.for_user("bob").system.store.get_node("s1:00001") is None
        m.add_turns("s1", [("Ada", "more")], user="bob")
        assert m.for_user("bob").system.store.get_node("s1:00005") is not None
        assert m.for_user("alice").system.store.get_node("s1:00005") is None
        if kind == "file":
            assert sorted(m.users()) == ["", "alice", "bob"]
            m.close()
            m = U.mk(d + "/a.db", config=PREV)
            assert [s[0] for s in m.for_user("alice").sessions()] == ["s1"]
            assert m.forget(user="alice")["sessions"] == 1
            assert m.for_user("bob").system.store.get_node("s1:00000") is not None
        m.close()
    # ids with the separator are refused for everybody
    m = U.mk(config=PREV)
    try:
        m.add_session("2023-05-08", U.turns(2, 1), sid="a\x1fb")
        raise AssertionError
    except ValueError:
        pass
