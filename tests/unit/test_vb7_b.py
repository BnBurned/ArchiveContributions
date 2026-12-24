"""Faster recall outside the embedder: the settings `ram_links` and `parallel_recall`, the
bound on relation lines and the compact access log. None of them changes a result."""

from __future__ import annotations

import random
import sqlite3
import subprocess
import sys
import threading

import pytest

from archive.contracts import AccessReason, Edge
from archive.limbo import limbo as limbo_module
from archive.limbo.helper import releases_gil
from archive.ltm import sqlite_store
from archive.tokens import CharTokenCounter
from archive.vb7 import Archive
from test_vb6_p import SPEAKERS, fill, holders, idle, marked, opened, text

QUESTIONS = ("What did Ada say about the cat?", "When is the train to İstanbul?", "dog garden last week",
             "Who works in the ofisi?")
COMBINATIONS = [(links, parallel) for links in (False, True) for parallel in (False, True)]


class NoBound(CharTokenCounter):
    """A subclass of the counter: the packer skips nothing with it."""


@pytest.fixture
def on_the_helper(monkeypatch):
    """The hashing embedder runs on the helper thread too, so that the thread is tested."""
    monkeypatch.setattr(limbo_module, "releases_gil", lambda embedder: True)


def state(m, question: str, user: str | None = None):
    m.recall(question, user=user)
    lim = (m if user is None else m.for_user(user)).system.limbo
    return lim.render(), lim.entries, dict(lim._aliases), lim.used_tokens


def reference(path, window, **cfg):
    m = Archive.open(path, config={"embedder": "hashing", "ram_links": False, "parallel_recall": False,
                                   "keep_cache": False, "warm_start": "off", **cfg}, window=window)
    real = m._spawn

    def spawn(user):
        view = real(user)
        view.system.limbo.counter = NoBound()
        return view

    m._spawn = spawn
    m.system.limbo.counter = NoBound()
    return m


def random_write(m, rng: random.Random, n: int, user: str | None) -> None:
    view = m if user is None else m.for_user(user)
    store = view.system.limbo.store
    kind = rng.choice(("add", "turns", "edit", "forget", "edge", "close", "purge", "other", "none"))
    turns = [i for i in store.node_ids() if i.startswith("s") and ":" in i]
    if kind == "add":
        view.add_session("2023-07-01", [(rng.choice(SPEAKERS), text(rng)) for _ in range(4)], sid=f"n{n}")
    elif kind == "turns" and turns:
        view.add_turns(rng.choice(turns).rsplit(":", 1)[0], [(rng.choice(SPEAKERS), text(rng))])
    elif kind == "edit" and turns:
        view.edit(rng.choice(turns).split("#")[0], text(rng))
    elif kind == "forget" and turns:
        view.forget(ids=[rng.choice(turns).split("#")[0]])
    elif kind == "edge" and len(turns) > 1:
        a, b = rng.sample(turns, 2)
        store.add_edge(Edge(f"x{n}", a, b, rng.choice(("mentions", "a much longer relation name")), 0.9))
    elif kind == "close" and turns:
        edges = [e for e in store.edges_of(rng.choice(turns))]
        if edges:
            store.close_edge(rng.choice(edges).id)
    elif kind == "purge" and turns:
        store.purge_nodes([rng.choice(turns)])
    elif kind == "other":
        store.update_node(rng.choice(store.node_ids()), label=f"a new label {n}")


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("seed,window", [(1, 4096), (2, 16384), (3, 32768)])
def test_every_combination_gives_the_same_results(tmp_path, seed, window, compact, on_the_helper):
    rng = random.Random(seed)
    path = str(tmp_path / "m.db")
    m = opened(tmp_path, window, compact_pack=compact)
    fill(m, rng, sessions=10)
    fill(m.for_user("bob"), rng, sessions=4)
    m.close()
    readers = [opened(tmp_path, window, compact_pack=compact, ram_links=links, parallel_recall=parallel,
                      warm_start="on" if seed == 2 else "off")
               for links, parallel in COMBINATIONS]
    ref = reference(path, window, compact_pack=compact)
    for n in range(30):
        user = rng.choice((None, None, "bob"))
        random_write(rng.choice([*readers, ref]), rng, n, user)
        question = rng.choice(QUESTIONS)
        user = rng.choice((None, "bob"))
        want = state(ref, question, user)
        for combination, reader in zip(COMBINATIONS, readers, strict=True):
            assert state(reader, question, user) == want, (n, combination)
    assert all(r._family.helper._thread is not None for (_, parallel), r in zip(COMBINATIONS, readers, strict=True)
               if parallel)
    for reader in (*readers, ref):
        reader.close()


def test_switching_while_open_and_the_ram(tmp_path, on_the_helper):
    m = opened(tmp_path, 8192, warm_start="on")
    fill(m, random.Random(4))
    m.close()
    m = opened(tmp_path, 8192, warm_start="on")
    store = m.system.limbo.store
    assert len(store._adj) == len(store.node_ids())  # the warm start read them
    want = state(m, QUESTIONS[0])
    m.set(ram_links=False)
    assert store._adj == {}
    assert state(m, QUESTIONS[0]) == want and store._adj == {}
    m.set(ram_links=True, parallel_recall=False)
    assert state(m, QUESTIONS[0]) == want and store._adj and m.system.limbo.helper is None
    m.system.store.drop_caches()
    assert store._adj == {}
    m.close()


def test_relation_lookups_that_cannot_fit_are_skipped(tmp_path, monkeypatch):
    m = opened(tmp_path, 8192)
    fill(m, random.Random(5), sessions=40)
    asked, real = [], limbo_module.node_relations
    monkeypatch.setattr(limbo_module, "node_relations", lambda *a, **k: asked.append(1) or real(*a, **k))
    want = [state(m, q) for q in QUESTIONS]
    few, asked[:] = len(asked), []
    m.system.limbo.counter = NoBound()
    assert [state(m, q) for q in QUESTIONS] == want
    lines = sum(w[0].count("\n  relations: ") for w in want)
    assert lines <= few < len(asked) / 4
    m.close()


# ------------------------------------------------------------------ the helper thread
def test_the_thread_is_one_and_ends_with_the_memory(tmp_path, on_the_helper):
    m = opened(tmp_path)
    fill(m, random.Random(6), sessions=3)
    for q in QUESTIONS:
        m.recall(q)
        m.recall(q, user="bob")
    helper = m._family.helper
    thread = helper._thread
    assert thread is not None and thread.is_alive()
    assert m.for_user("bob").system.limbo.helper is helper
    m.close()
    assert not thread.is_alive()


def test_a_cached_vector_and_a_custom_embedder_use_no_thread(tmp_path, monkeypatch):
    m = opened(tmp_path)
    fill(m, random.Random(6), sessions=3)
    monkeypatch.setattr(limbo_module, "releases_gil", releases_gil)  # the real rule
    m.recall("cat")
    assert m._family.helper._thread is None
    monkeypatch.setattr(limbo_module, "releases_gil", lambda embedder: True)
    lim = m.system.limbo
    asked = []
    lim.helper = type("Spy", (), {"submit": lambda self, *a: asked.append(1)})()
    lim._qmemo = None
    m.recall("cat")
    m.recall("cat")  # the vector of the same question is kept
    assert len(asked) == 1
    m.close()


def test_errors_of_the_embedder_and_of_the_work_ahead(tmp_path, monkeypatch, on_the_helper):
    m = opened(tmp_path)
    fill(m, random.Random(6), sessions=3)
    want = state(m, "cat garden")
    lim = m.system.limbo

    def broken(texts):
        raise RuntimeError("no model")

    works = lim.embedder.embed
    monkeypatch.setattr(lim.embedder, "embed", broken)
    lim._qmemo = None
    with pytest.raises(RuntimeError, match="no model"):
        m.recall("cat garden")
    monkeypatch.setattr(lim.embedder, "embed", works)
    assert state(m, "cat garden") == want
    real = type(lim)._speakers
    calls = []

    def once(self):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("ahead")
        return real(self)

    monkeypatch.setattr(type(lim), "_speakers", once)
    lim._qmemo = None
    assert state(m, "cat garden") == want
    m.close()


def test_recalls_from_several_threads_and_close(tmp_path, on_the_helper):
    m = opened(tmp_path)
    fill(m, random.Random(8), sessions=5)
    want = {q: m.recall(q) for q in QUESTIONS}
    wrong = []

    def ask(n):
        for i in range(20):
            q = QUESTIONS[(n + i) % len(QUESTIONS)]
            if m.recall(q) != want[q]:
                wrong.append(q)

    threads = [threading.Thread(target=ask, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not wrong
    m.close()


# ------------------------------------------------------------------ the access log
def batched(db) -> list[str]:
    """Every id of the new log: the rows not yet indexed, and the index."""
    ids = []
    for (blob,) in db.execute("SELECT ids FROM access_tail"):
        ids += sqlite_store._unpack_ids(blob)
    for node, places in db.execute("SELECT id, rows FROM access_index"):
        ids += [node] * len(places)
    return ids


def logged(path) -> list[str]:
    """Every node id in the access log of the file, old rows and new."""
    db = sqlite3.connect(path)
    try:
        ids = [r[0] for r in db.execute("SELECT node_id FROM access_log")]
        return ids + batched(db)
    finally:
        db.close()


def two_users(tmp_path):
    m = opened(tmp_path)
    for user in ("", "bob"):
        m.add_session("2023-05-08", [("Ada", "I adopted a cat"), ("Can", "What is the cat called?")], sid="s0",
                      user=user)
    return m, str(tmp_path / "m.db")


def reasons(store, nid):
    return [(e.reason, e.task_id) for e in store.access_history(nid)]


def test_one_row_per_call_and_the_history(tmp_path):
    m, path = two_users(tmp_path)
    store, bob = m.system.limbo.store, m.for_user("bob").system.limbo.store
    db = sqlite3.connect(path)
    # rows as earlier versions wrote them
    db.execute("INSERT INTO access_log (node_id, at, reason, task_id) VALUES ('s0:00000', 9e15, 'read', 'old2')")
    db.execute("INSERT INTO access_log (node_id, at, reason, task_id) VALUES ('s0:00000', 1, 'read', 'old1')")
    db.commit()
    store.log_access(["s0:00000", "s0:00001", "s0:00000"], AccessReason.SEARCH, "a")
    bob.log_access(["s0:00000"], AccessReason.FOCUS, "b")
    want = [("read", "old1"), ("search", "a"), ("search", "a"), ("read", "old2")]
    assert reasons(store, "s0:00000") == want and reasons(bob, "s0:00000") == [("focus", "b")]
    store.core.flush(1.0)
    assert db.execute("SELECT COUNT(*) FROM access_call").fetchone()[0] == 2
    assert reasons(store, "s0:00000") == want and reasons(bob, "s0:00000") == [("focus", "b")]
    with store.tx():  # part of a transaction
        store.log_access(["s0:00001"], AccessReason.FOCUS, "t")
    assert reasons(store, "s0:00001") == [("search", "a"), ("focus", "t")]
    db.close()
    m.close()


def test_purge_takes_the_node_out_of_every_row(tmp_path):
    m, path = two_users(tmp_path)
    store, bob = m.system.limbo.store, m.for_user("bob").system.limbo.store
    store.log_access(["s0:00000", "s0:00001", "s0:00000"], AccessReason.SEARCH)
    store.log_access(["s0:00000"], AccessReason.READ)
    bob.log_access(["s0:00000", "s0:00001"], AccessReason.READ)
    store.core.flush(1.0)
    store.log_access(["s0:00000", "s0:00001"], AccessReason.READ)  # still queued
    out = store.purge_nodes(["s0:00000"])
    assert out["access"] == 4  # three from the first flush and the queued one
    assert sorted(logged(path)) == sorted(["s0:00001", "s0:00001", "bob\x1fs0:00000", "bob\x1fs0:00001"])
    m.forget(user="bob")
    assert sorted(logged(path)) == ["s0:00001", "s0:00001"]
    m.close()


def test_a_forget_over_many_sessions_goes_through_the_log_once(tmp_path, monkeypatch):
    m = opened(tmp_path)
    for i in range(6):
        m.add_session("2023-05-08", [("Ada", f"cat number {i}"), ("Can", "what a cat")], sid=f"s{i}")
    store, path = m.system.limbo.store, str(tmp_path / "m.db")
    for i in range(6):
        store.log_access([f"s{i}:00000", f"s{i}:00001", f"s{(i + 1) % 6}:00000"], AccessReason.READ)
    store.core.flush(1.0)
    before = sorted(logged(path))
    scans, real = [], sqlite_store.SQLiteLTM._clean_log
    monkeypatch.setattr(sqlite_store.SQLiteLTM, "_clean_log", lambda *a: scans.append(1) or real(*a))
    ids = [f"s{i}:00000" for i in range(4)]
    plan = m._forget_plan

    def fails(*a):
        plan(*a)
        raise RuntimeError("late")

    monkeypatch.setattr(m, "_forget_plan", fails)
    with pytest.raises(RuntimeError):
        m.forget(ids=ids)
    assert sorted(logged(path)) == before and not scans and store.core.log_gone is None
    monkeypatch.setattr(m, "_forget_plan", plan)
    out = m.forget(ids=ids)
    assert len(scans) == 1 and out["access"] == sum(before.count(i) for i in ids) == 8
    assert sorted(logged(path)) == [i for i in before if i not in ids]
    m.close()


def test_every_node_is_looked_at_only_after_an_earlier_version_removed_some(tmp_path, monkeypatch):
    m, path = two_users(tmp_path)
    m.add_session("2023-05-09", [("Ada", "the dog"), ("Can", "which dog?")], sid="s1")
    store, bob = m.system.limbo.store, m.for_user("bob").system.limbo.store
    store.log_access(["s0:00000", "s1:00000"], AccessReason.READ)
    bob.log_access(["s0:00000", "s0:00001"], AccessReason.READ)
    store.core.flush(1.0)
    looked, real = [], sqlite_store._clean_rows
    monkeypatch.setattr(sqlite_store, "_clean_rows", lambda db, gone, removed_nodes: looked.append(removed_nodes)
                        or real(db, gone, removed_nodes))
    m.forget(ids=["s1:00000"])
    assert looked == [False]
    db = sqlite3.connect(path)  # an earlier version removes a node of the other user
    db.execute("DELETE FROM nodes WHERE id = ?", ("bob\x1fs0:00001",))
    db.commit()
    db.close()
    looked.clear()
    m.forget(ids=["s0:00000"])
    assert looked == [True] and sorted(logged(path)) == ["bob\x1fs0:00000"]
    m.close()


def test_queued_ids_of_nodes_removed_elsewhere(tmp_path):
    m, path = two_users(tmp_path)
    store = m.system.limbo.store
    other = opened(tmp_path)
    store.log_access(["s0:00000", "s0:00001"], AccessReason.READ)
    other.forget(ids=["s0:00000"])  # this process: told at once
    assert [r[4] for r in store.core.pending_access] == [["s0:00001"]]
    code = ("import sys\nfrom archive.vb7 import Archive\n"
            "m = Archive.open(sys.argv[1], config={'embedder': 'hashing'})\nm.forget(ids=['s0:00001'])\nm.close()\n")
    subprocess.run([sys.executable, "-c", code, path], check=True, timeout=60)
    store.count_nodes()  # the next operation notices
    assert store.core.pending_access == [] and logged(path) == []
    other.close()
    m.close()


def test_a_removal_by_an_earlier_version_is_cleaned_at_open(tmp_path):
    m, path = two_users(tmp_path)
    m.system.limbo.store.log_access(["s0:00000", "s0:00001"], AccessReason.READ)
    m.close()
    db = sqlite3.connect(path)  # such a version knows nothing of the new tables
    db.execute("DELETE FROM nodes WHERE id = 's0:00000'")
    db.commit()
    db.close()
    assert "s0:00000" in logged(path)
    opened(tmp_path).close()
    assert logged(path) == ["s0:00001"]
    db = sqlite3.connect(path)
    assert not db.execute("SELECT 1 FROM meta WHERE key = 'log_sweep'").fetchone()
    db.close()


def test_the_index_loses_a_node_the_moment_an_earlier_version_removes_it(tmp_path, monkeypatch):
    monkeypatch.setattr(sqlite_store, "LOG_BLOCK", 2)
    m, path = two_users(tmp_path)
    store = m.system.limbo.store
    for i in range(4):
        store.log_access(["s0:00000", "s0:00001"], AccessReason.READ, str(i))
    store.core.flush(1.0)
    m.close()
    db = sqlite3.connect(path)
    assert db.execute("SELECT COUNT(*) FROM access_index").fetchone()[0] == 4
    db.execute("DELETE FROM nodes WHERE id = 's0:00000'")
    db.commit()
    assert sorted(batched(db)) == ["s0:00001"] * 4
    db.close()


@pytest.mark.parametrize("block,seed", [(3, 1), (3, 2), (8, 3), (8, 4), (128, 5)])
def test_the_log_against_a_plain_list(tmp_path, monkeypatch, block, seed):
    """Random calls, writes and removals by two connections and two users, compared with a list."""
    monkeypatch.setattr(sqlite_store, "LOG_BLOCK", block)
    rng = random.Random(seed)
    mems = [opened(tmp_path), opened(tmp_path)]
    path, users = str(tmp_path / "m.db"), ("", "bob")
    model: list[tuple[str, str, str, list[str]]] = []  # user, reason, task, ids
    sids: dict[str, list[str]] = {u: [] for u in users}
    made = 0

    def store(k, user):
        return (mems[k].for_user(user) if user else mems[k]).system.limbo.store

    def add(user):
        nonlocal made
        made += 1
        mems[0].add_session("2023-05-08", [("Ada", f"cat number {made}"), ("Can", "what a cat"),
                                           ("Ada", "it sleeps")], sid=f"s{made}", user=user)
        sids[user].append(f"s{made}")

    def nodes(user):
        return [f"{s}:{i:05d}" for s in sids[user] for i in range(3)]

    def flush():
        for mem in mems:
            mem.system.limbo.store.core.flush(1.0)

    def drop(user, gone):
        removed = sum(i in gone for u, _, _, ids in model if u == user for i in ids)
        model[:] = [(u, r, t, ids if u != user else [i for i in ids if i not in gone]) for u, r, t, ids in model]
        return removed

    def check():
        for user in users:
            for node in rng.sample(nodes(user), min(4, len(nodes(user)))):
                want = [(r, t) for u, r, t, ids in model if u == user for i in ids if i == node]
                got = [(e.reason.value, e.task_id) for e in store(rng.randrange(2), user).access_history(node)]
                assert sorted(got) == sorted(want), node
                assert [int(t) for _, t in got] == sorted(int(t) for _, t in got)  # oldest first

    for u in users:
        add(u), add(u)
    for step in range(250):
        user, k, what = rng.choice(users), rng.randrange(2), rng.random()
        if what < 0.70 and sids[user]:
            ids = [rng.choice(nodes(user)) for _ in range(rng.randrange(1, 9))]  # repeats too
            reason = rng.choice([AccessReason.READ, AccessReason.SEARCH, AccessReason.FOCUS])
            st = store(k, user)
            flush() if k else None  # equal order: what the first connection holds goes in first
            st.log_access(ids, reason, str(step))
            st.core.flush(1.0) if k else None
            model.append((user, reason.value, str(step), ids))
        elif what < 0.75:
            add(user)
        elif what < 0.85 and len(sids[user]) > 1:
            flush()
            sid = rng.choice(sids[user])
            gone = {f"{sid}:{i:05d}" for i in range(3)}
            if rng.random() < 0.5:
                sids[user].remove(sid)
                assert mems[k].forget(sid=sid, user=user)["access"] == drop(user, gone)
            else:
                one = f"{sid}:{rng.randrange(3):05d}"
                before = set(nodes(user))
                out = mems[k].forget(ids=[one], user=user)
                db = sqlite3.connect(path)
                left = {r[0].split("\x1f")[-1] for r in db.execute(
                    "SELECT id FROM nodes WHERE user = ? AND valid_to IS NULL", (user,))} & before
                db.close()
                assert out["access"] == drop(user, before - left)
                sids[user] = [s for s in sids[user] if any(n.startswith(s + ":") for n in left)]
                if len(left) != len(sids[user]) * 3:  # a shortened session: leave it alone
                    sids[user] = [s for s in sids[user] if sum(n.startswith(s + ":") for n in left) == 3]
        elif what < 0.87 and user:
            flush()
            out = store(k, user).purge_user()
            assert out["access"] == drop(user, set(nodes(user)) | {i for u, _, _, ids in model if u == user for i in ids})
            sids[user] = []
            add(user)
        elif what < 0.90:
            mems[k].close()
            mems[k] = opened(tmp_path)
        if step % 25 == 24:
            check()
    flush()
    check()
    alive = [i for u, _, _, ids in model for i in ids]
    assert sorted(i.split("\x1f")[-1] for i in logged(path)) == sorted(alive)
    for mem in mems:
        mem.close()


def test_flush_waits_for_the_snapshot_of_another_thread(tmp_path):
    """A warm start reads in a snapshot of its own: a flush meanwhile must not do nothing."""
    m, path = two_users(tmp_path)
    store = m.system.limbo.store
    store.log_access(["s0:00000"], AccessReason.READ)
    inside, leave = threading.Event(), threading.Event()

    def reading():
        with store.op(snapshot=True):
            inside.set()
            leave.wait(10)

    other = threading.Thread(target=reading)
    other.start()
    assert inside.wait(10)
    timer = threading.Timer(0.05, leave.set)
    timer.start()
    store.core.flush(5.0)
    assert store.core.pending_access == [] and logged(path) == ["s0:00000"]
    other.join()
    timer.join()
    with store.op(snapshot=True):  # its own: nothing can be written inside it
        store.log_access(["s0:00001"], AccessReason.READ)
        store.core.flush(5.0)
        assert len(store.core.pending_access) == 1
    m.close()


def test_no_call_of_a_user_an_earlier_version_forgot_stays(tmp_path, monkeypatch):
    monkeypatch.setattr(sqlite_store, "LOG_BLOCK", 2)
    m, path = two_users(tmp_path)
    bob = m.for_user("bob").system.limbo.store
    for i in range(3):  # two calls indexed, one not yet
        bob.log_access(["s0:00000"], AccessReason.READ, f"bob{i}")
    m.system.limbo.store.log_access(["s0:00000"], AccessReason.READ, "mine")
    bob.core.flush(1.0)
    m.close()
    db = sqlite3.connect(path)
    db.execute("DELETE FROM nodes WHERE user = 'bob'")
    db.commit()
    db.close()
    opened(tmp_path).close()
    db = sqlite3.connect(path)
    assert db.execute("SELECT user, task_id FROM access_call").fetchall() == [("", "mine")]
    assert logged(path) == ["s0:00000"]
    db.close()


def test_a_file_without_the_new_table_opens_as_it_is(tmp_path):
    m, path = two_users(tmp_path)
    want = state(m, "cat")
    m.close()
    db = sqlite3.connect(path)
    db.executescript("DROP TRIGGER access_gone; DROP TABLE access_call; DROP TABLE access_tail; DROP TABLE access_index;")
    db.execute("INSERT INTO access_log (node_id, at, reason) VALUES ('s0:00000', 9e15, 'read')")
    db.commit()
    db.close()
    m = opened(tmp_path)
    assert state(m, "cat") == want
    hist = m.system.limbo.store.access_history("s0:00000")
    assert hist[-1].reason == AccessReason.READ and len(hist) == 2
    m.close()


# ------------------------------------------------------------------ nothing removed stays
@pytest.mark.parametrize("how", ["forget", "purge", "forget_user"])
@pytest.mark.parametrize("links,parallel", COMBINATIONS)
def test_removed_ids_leave_the_ram_and_the_log(tmp_path, how, links, parallel, on_the_helper):
    mark = "".join(["Zqx", "session"])
    cfg = {"ram_links": links, "parallel_recall": parallel, "warm_start": "on"}
    m = opened(tmp_path, 8192, **cfg)
    for user in ("", "bob"):
        m.add_session("2023-05-08", [("Ada", "I adopted a cat"), ("Can", "What is the cat called?")],
                      sid=mark + user, user=user)
        m.add_session("2023-05-09", [("Ada", "the cat sleeps")], sid="s1", user=user)
    other = opened(tmp_path, 8192, **cfg)
    for mem in (m, other):
        for user in (None, "bob"):
            for _ in range(2):
                mem.recall("Where does the cat sleep?", user=user)
    assert holders(mark)
    for user in ("", "bob"):
        ids = [f"{mark}{user}:00000", f"{mark}{user}:00001", mark + user]
        if how == "forget":
            m.forget(sid=mark + user, user=user)
        elif how == "purge":
            view = m.for_user(user)
            view.system.store.purge_nodes(ids)
            with view._tx():
                view._del_row(mark + user)
        elif user:
            m.forget(user=user)
        else:
            m.forget(sid=mark)
        del ids  # the walk would find this list
    for mem in (m, other):  # what stays shown: short references and pins (ids) of the last block
        for view in (mem, mem.for_user("bob")):
            view.system.limbo.clear()
    assert holders(mark) == []
    other.close()
    m.close()
    assert not [i for i in logged(str(tmp_path / "m.db")) if mark in i]


# ------------------------------------------------------------------ a connection in use
def forget_marked(m) -> None:
    for user in ("", "bob"):
        m.forget(ids=["s0:00000", "s0:00001"], user=user)


@pytest.mark.parametrize("lock_of", ["family", "store"])  # a memory call holds the one, warm() the other
def test_a_removal_told_between_an_operation_and_the_release(tmp_path, lock_of):
    m, other, mark = marked(tmp_path, False, True)
    idle(m, other)
    store = other.system.limbo.store
    lock = other._family.lock if lock_of == "family" else store.core.lock
    inside, go = threading.Event(), threading.Event()

    def use():
        with lock:
            with store.op():
                pass
            inside.set()
            go.wait(30)

    thread = threading.Thread(target=use)
    thread.start()
    assert inside.wait(30)
    forget_marked(m)
    assert holders(mark)  # in use: not yet
    go.set()
    thread.join(30)
    assert holders(mark) == [] and not store.core.stale_users
    other.close()
    m.close()


def test_a_removal_is_done_before_a_waiting_thread_gets_the_connection(tmp_path):
    m, other, mark = marked(tmp_path, False, True)
    idle(m, other)
    core = other.system.limbo.store.core
    waiting, inside, go = threading.Event(), threading.Event(), threading.Event()

    def use():
        waiting.set()
        with core.lock:
            inside.set()
            go.wait(30)

    thread = threading.Thread(target=use)
    with other.system.limbo.store.op():
        thread.start()
        assert waiting.wait(30)
        forget_marked(m)
        assert holders(mark)
    assert inside.wait(30)  # the other thread has the connection now
    assert holders(mark) == []
    go.set()
    thread.join(30)
    other.close()
    m.close()
