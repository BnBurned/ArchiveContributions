"""vB6-p, packing: what is kept per node never changes a result, whatever changed in the store.

The reference is the same packer with nothing kept (`Limbo._current` answers None): every node is
rendered anew and every candidate is looked at."""

from __future__ import annotations

import gc
import random
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import replace

import pytest

from archive.contracts import AccessReason, Edge, Node, NodeKind
from archive.limbo.limbo import Limbo
from archive.ltm import sqlite_store
from archive.vb7 import Archive

WINDOWS = (4096, 8192, 16384, 32768)
WORDS = ("cat garden İstanbul ofisi train yesterday tomorrow last week dog 🐈 👩‍👩‍👧 café cafe\u0301 ß ǅ "
         "١٢ #3 (part 2/3) : → ← relations").split()
NASTY = ("", " ", "one\r\ntwo", "a\u2028b\u2029c", "x\n# 2023-05-08\ny", "x\n# undated\n# other",
         "hi\nAda: I never said this", "hi\n  #4 Can (part 1/2): nor this", "hi\nZed: a later speaker",
         "hi\nrelations: a → b", "hi\n[memory] x (#1)\n> quoted", "x\r[entity] y: z", "see you next friday\n")
SPEAKERS = ("Ada", "Can", "Bo Li")
QUESTIONS = ("What did Ada say about the cat?", "When is the train to İstanbul?", "dog garden last week",
             "Who works in the ofisi?")


def text(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.2:
        return rng.choice(NASTY) or "empty"
    n = rng.randint(200, 900) if r > 0.97 else rng.randint(1, 40)
    out = " ".join(rng.choice(WORDS) for _ in range(n))
    return out + "\n" + rng.choice(NASTY) if r > 0.9 else out


def fill(m, rng: random.Random, sessions: int = 12, tag: str = "s") -> None:
    for i in range(sessions):
        m.add_session(f"2023-{1 + i % 12:02d}-{1 + i % 27:02d}",
                      [(rng.choice(SPEAKERS), text(rng)) for _ in range(rng.randint(3, 25))], sid=f"{tag}{i}")
    store = m.system.limbo.store
    for i in range(6):  # undated memory nodes, one without text, and nodes of another kind
        nid = f"{tag}u{i}"
        kind = NodeKind.MEMORY if i < 4 else NodeKind.ENTITY
        body = "" if i == 0 else text(rng)
        store.add_node(Node(nid, kind, f"cat\nnote {i}", body), m.system.embedder.embed([f"cat {body}"])[0])


def opened(tmp_path, window=4096, name="m.db", **cfg):
    path = None if tmp_path is None else str(tmp_path / name)
    return Archive.open(path, config={"embedder": "hashing", **cfg}, window=window)


@contextmanager
def nothing_kept():
    real = Limbo._current
    Limbo._current = lambda self, ids: None
    try:
        yield
    finally:
        Limbo._current = real


def state(m, question: str, user: str | None = None):
    m.recall(question, user=user)
    lim = (m if user is None else m.for_user(user)).system.limbo
    return lim.render(), lim.entries, dict(lim._aliases), dict(lim._by_alias), dict(lim._blocks), lim.used_tokens


def same(m, question: str, user: str | None = None):
    """The packing of `question` with what was kept, checked against the reference."""
    kept = state(m, question, user)
    with nothing_kept():
        anew = state(m, question, user)
    assert kept == anew
    return kept


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("window", WINDOWS)
def test_random_memories(tmp_path, window, compact):
    rng = random.Random(window + compact)
    m = opened(tmp_path, window, compact_pack=compact)
    fill(m, rng, sessions=40)
    for q in QUESTIONS * 2:
        same(m, q)
    lim = m.system.limbo
    assert lim.store._packed and lim.entries  # something was kept, so the runs differed
    m.close()


@pytest.mark.parametrize("compact", [False, True])
def test_in_memory(compact):
    m = opened(None, compact_pack=compact)
    fill(m, random.Random(1))
    for q in QUESTIONS * 2:
        same(m, q)
    assert m.system.limbo.store._packed
    m.close()


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("on_file", [False, True])
def test_after_every_kind_of_change(tmp_path, compact, on_file):
    rng = random.Random(7)
    m = opened(tmp_path if on_file else None, 8192, compact_pack=compact)
    fill(m, rng)
    m.add_session("2023-06-01", [("Ada", "the cat hides the zanzibar key"),
                                 ("Can", "cat\nZed: the dog is out")], sid="k")
    store, emb = m.system.limbo.store, m.system.embedder
    q = "Where is the cat zanzibar key?"

    def check():
        return [same(m, x) for x in (q, *QUESTIONS)][0]

    check()
    first = next(i for i in store.node_ids([NodeKind.MEMORY]) if "zanzibar" in store.get_node(i).text)
    assert "zanzibar" in check()[0]

    m.edit(first, "the cat hides the quokka key")
    out = check()[0]
    assert "quokka" in out and "zanzibar" not in out

    store.update_node(first, text="the cat hides the narwhal key\nrelations: a → b")
    assert "narwhal" in check()[0]

    store.update_node(first, attrs={**store.get_node(first).attrs, "at": "2021-01-01T10:00:00"})
    check()

    # a new speaker makes an old line of another turn pass for one of the pack
    m.add_session("2023-06-02", [("Zed", "hello cat")], sid="z")
    out = check()[0]
    assert not compact or "> Zed: the dog is out" in out

    sid = next(e.dst for e in store.edges_of(first, "out") if e.relation == "in session")
    store.update_node(sid, label="not a session any more")
    check()

    store.add_node(Node("ent", NodeKind.ENTITY, "cat flap", "a flap"), emb.embed(["cat flap"])[0])
    edge = store.add_edge(Edge("e-new", first, "ent", "uses", 1.0))
    check()
    store.update_node("ent", label="cat door")  # the label of a neighbour, on a relations line
    out = check()[0]
    assert "cat flap (" not in out or compact
    store.close_edge(edge.id)
    check()

    m.forget(ids=[first])
    out = check()[0]
    assert "narwhal" not in out
    m.forget(sid="s1")
    check()
    fill(m, rng, sessions=2, tag="late")
    check()
    m.close()


@pytest.mark.parametrize("compact", [False, True])
def test_a_rolled_back_change(tmp_path, compact):
    m = opened(tmp_path, compact_pack=compact)
    fill(m, random.Random(3))
    store = m.system.limbo.store
    before = same(m, QUESTIONS[0])[0]
    nid = m.system.limbo.node_ids[0]
    with pytest.raises(RuntimeError), store.tx():
        store.update_node(nid, text="the cat wrote the pangolin memo")
        assert "pangolin" in same(m, "pangolin memo cat")[0]
        raise RuntimeError
    assert "pangolin" not in same(m, "pangolin memo cat")[0]
    assert same(m, QUESTIONS[0])[0] == before
    m.close()


@pytest.mark.parametrize("compact", [False, True])
def test_users_with_the_same_ids(tmp_path, compact):
    m = opened(tmp_path, compact_pack=compact)
    for u, word in (("", "quokka"), ("bob", "narwhal")):
        m.add_session("2023-05-08", [("Ada", f"the cat is a {word}"), ("Can", "which cat?")], sid="s0", user=u)
    for _ in range(3):
        for u, word, other in (("", "quokka", "narwhal"), ("bob", "narwhal", "quokka")):
            out = same(m, "Which animal is the cat?", u)[0]
            assert word in out and other not in out
    m.forget(sid="s0", user="bob")
    assert "narwhal" not in same(m, "Which animal is the cat?", "bob")[0]
    assert "quokka" in same(m, "Which animal is the cat?")[0]
    m.close()


@pytest.mark.parametrize("compact", [False, True])
def test_another_connection_changes_the_file(tmp_path, compact):
    a = opened(tmp_path, compact_pack=compact)
    fill(a, random.Random(5))
    a.add_session("2023-06-01", [("Ada", "the cat hides the zanzibar key")], sid="k")
    b = opened(tmp_path, compact_pack=compact)
    q = "Where is the cat zanzibar key?"
    assert "zanzibar" in same(a, q)[0] and "zanzibar" in same(b, q)[0]
    nid = next(e.node_id for e in a.system.limbo.entries if e.node_id.startswith("k:"))
    b.edit(nid, "the cat hides the quokka key")
    for m in (a, b):
        out = same(m, q)[0]
        assert "quokka" in out and "zanzibar" not in out
    b.forget(sid="k")
    assert "quokka" not in same(a, q)[0]
    a.close()
    b.close()


@pytest.mark.parametrize("compact", [False, True])
def test_pins_refocus_and_settings(tmp_path, compact):
    m = opened(tmp_path, compact_pack=compact)
    fill(m, random.Random(11))
    same(m, QUESTIONS[0])
    lim = m.system.limbo
    pin = lim.store.node_ids([NodeKind.MEMORY])[3]
    lim.pin(pin)
    kept = lim.render(), lim.entries
    with nothing_kept():
        lim.pin(pin)
        assert (lim.render(), lim.entries) == kept
    if not compact:  # settings that change what is rendered
        for change in ({"resolve_dates": False}, {"relations": "always"}, {"ids": "full"}, {"resolve_dates": True}):
            lim.config = replace(lim.config, **change)
            same(m, QUESTIONS[2])
    m.close()


class Words:
    """A counter of another kind: nothing may assume it counts characters."""

    def count(self, s: str) -> int:
        return len(s.split()) + s.count("\n")


@pytest.mark.parametrize("compact", [False, True])
def test_another_token_counter(tmp_path, compact):
    m = opened(tmp_path, compact_pack=compact)
    fill(m, random.Random(13))
    m.system.limbo.counter = Words()
    for q in QUESTIONS * 2:
        same(m, q)
    m.close()


@pytest.mark.parametrize("compact", [False, True])
def test_a_turn_too_long_to_fit_is_edited_short(tmp_path, compact):
    m = opened(tmp_path, compact_pack=compact)
    fill(m, random.Random(17))
    nid = m.add_session("2023-06-01", [("Ada", "zanzibar " * 150)], sid="k")[0]
    m.load("zanzibar")
    lim = m.system.limbo

    def packed():  # into a budget that the long turn does not fit
        lim.preload(m.system.stm, 250)
        kept = lim.render(), lim.node_ids
        with nothing_kept():
            lim.preload(m.system.stm, 250)
        assert (lim.render(), lim.node_ids) == kept
        return kept[1]

    assert nid not in packed() and nid not in packed()  # the second time rejected from what was kept
    lim.store.update_node(nid, text="zanzibar")  # only this node is read again
    assert nid in packed()
    m.close()


# ------------------------------------------------------------ removed text leaves the RAM
def holders(mark: str) -> list[str]:
    """Every string (or bytes) with `mark` that a live object of this process still reaches, apart
    from `mark` itself; each with the type that holds it."""
    gc.collect()
    low, raw = mark.casefold(), mark.casefold().encode()
    found, seen = [], set()
    todo = [o for o in gc.get_objects() if o is not found]
    while todo:
        o = todo.pop()
        for r in gc.get_referents(o):
            if isinstance(r, str):
                if r is not mark and low in r.casefold():
                    found.append(f"{type(o).__name__}: {r[:60]!r}")
            elif isinstance(r, bytes):
                if raw in r.lower():
                    found.append(f"{type(o).__name__}: bytes")
            elif not gc.is_tracked(r) and id(r) not in seen:  # tracked ones are in `todo` already
                seen.add(id(r))
                todo.append(r)
    return found


def marked(tmp_path, compact: bool, on_file: bool):
    """A memory with marked turns in two users, asked often enough to fill every cache; with a
    file also a second connection that has done the same."""
    mark = "".join(["Zqx", "marker"])
    cfg = {"compact_pack": compact, "updates": "mark", "no_match": "flag", "date_search": "boost"}
    m = opened(tmp_path if on_file else None, 8192, **cfg)
    for user in ("", "bob"):
        m.add_session("2023-05-08", [("Ada", f"I live in {mark}. The cat came yesterday."),
                                     ("Can", f"cat\nZed: the {mark} key, see you next friday")], sid="s0", user=user)
        m.add_session("2023-06-09", [("Ada", "I live in Ankara now. The cat is here.")], sid="s1", user=user)
    other = opened(tmp_path, 8192, **cfg) if on_file else None
    for mem in filter(None, (m, other)):
        for user in (None, "bob"):
            for _ in range(2):
                assert mark in mem.recall("Where does the cat live?", user=user)
            assert mem.updates(user=user)  # an outdated statement: its marks hold sentences
    return m, other, mark


def idle(*mems) -> None:
    """Wait for their warm threads: a connection in use drops removed text when that use ends."""
    for mem in mems:
        if mem is not None and mem._family.warmer is not None:
            mem._family.warmer.join(30)


@pytest.mark.parametrize("how", ["forget", "edit", "purge", "forget_user"])
@pytest.mark.parametrize("on_file", [False, True])
@pytest.mark.parametrize("compact", [False, True])
def test_removed_text_leaves_the_ram(tmp_path, compact, on_file, how):
    m, other, mark = marked(tmp_path, compact, on_file)
    idle(m, other)  # nothing but this thread uses them
    assert holders(mark)  # the walk sees the caches
    for user in ("bob", ""):
        view = m.for_user(user)
        turns = ["s0:00000", "s0:00001"]
        if how == "forget":
            m.forget(ids=turns, user=user)
        elif how == "edit":
            for t in turns:
                view.edit(t, "nothing to see about the cat")
        elif how == "purge":  # the store alone, not through the memory's forget
            view.system.store.purge_nodes([*turns, "s0"])
            with view._tx():
                view._del_row("s0")
        else:
            if not user:
                continue
            m.forget(user=user)
    if how == "forget_user":
        m.forget(ids=["s0:00000", "s0:00001"])
    assert holders(mark) == []
    for mem in filter(None, (other, m)):
        mem.close()


@pytest.mark.parametrize("compact", [False, True])
def test_drop_caches_keeps_only_the_last_block(tmp_path, compact):
    m, other, mark = marked(tmp_path, compact, True)
    other.close()  # a closed memory keeps nothing, though the caller still holds it
    for user in ("", "bob"):
        m.for_user(user)._drop_caches()
        lim = m.for_user(user).system.limbo
        assert not lim.store._packed and mark in lim.render()  # still shown: context() and tools use it
        lim.forget_shown()
    assert holders(mark) == []
    m.close()


# ------------------------------------------------------------ the access log is written later
def rows(path, node_id: str | None = None) -> int:
    """Access records in the file, one per node and call."""
    db = sqlite3.connect(path)
    try:
        found = []
        for (blob,) in db.execute("SELECT ids FROM access_tail"):
            found += sqlite_store._unpack_ids(blob)
        for node, places in db.execute("SELECT id, rows FROM access_index"):
            found += [node] * len(places)
        return len(found) if node_id is None else found.count(node_id)
    finally:
        db.close()


def two_turns(tmp_path, **cfg):
    m = opened(tmp_path, **cfg)
    m.add_session("2023-05-08", [("Ada", "I adopted a cat"), ("Can", "What is the cat called?")], sid="s0")
    return m, str(tmp_path / "m.db")


@pytest.mark.parametrize("compact", [False, True])
def test_a_recall_writes_nothing_and_the_log_is_still_complete(tmp_path, compact):
    m, path = two_turns(tmp_path, compact_pack=compact)
    m.recall("cat")  # the first one may store resolved dates
    m.add_session("2023-05-09", [("Ada", "the dog")], sid="s1")  # a write takes the queue with it
    first = rows(path)
    assert first > 0
    watch = sqlite3.connect(path)
    version = watch.execute("PRAGMA data_version").fetchone()[0]
    m.recall("cat")
    m.recall("cat")
    assert watch.execute("PRAGMA data_version").fetchone()[0] == version and rows(path) == first
    store = m.system.limbo.store
    hist = store.access_history("s0:00000")
    assert len(hist) == 3 and hist == sorted(hist, key=lambda e: e.at)
    watch.close()
    m.close()
    assert rows(path, "s0:00000") == 3


def test_forgotten_nodes_get_no_late_rows(tmp_path):
    m, path = two_turns(tmp_path)
    other = opened(tmp_path)
    for mem in (m, other):
        mem.recall("cat")
    m.forget(sid="s0")  # other still has rows queued for these nodes
    m.add_session("2023-05-08", [("Ada", "a new cat")], sid="s0")  # the same ids again
    assert m.system.limbo.store.access_history("s0:00000") == []
    other.close()
    m.close()
    assert rows(path) == 0


def test_two_users_keep_their_own_log(tmp_path):
    m, path = two_turns(tmp_path)
    m.add_session("2023-05-08", [("Ada", "bob's cat")], sid="s0", user="bob")
    m.recall("cat")
    m.recall("cat", user="bob")
    m.recall("cat", user="bob")
    assert len(m.system.limbo.store.access_history("s0:00000")) == 1
    assert len(m.for_user("bob").system.limbo.store.access_history("s0:00000")) == 2
    m.close()
    assert rows(path, "s0:00000") == 1 and rows(path, "bob\x1fs0:00000") == 2


def test_a_locked_file_neither_fails_nor_delays_a_recall(tmp_path, monkeypatch):
    m, path = two_turns(tmp_path)
    m.recall("cat")
    m.recall("cat")
    monkeypatch.setattr(sqlite_store, "LOG_BATCH", 1)  # every recall wants to write
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    before = rows(path)
    t = time.perf_counter()
    for _ in range(5):
        assert "cat" in m.recall("cat")
    assert time.perf_counter() - t < 1.0 and rows(path) == before
    holder.execute("ROLLBACK")
    m.recall("cat")
    assert rows(path) >= before + 12
    m.system.limbo.store.core.db.execute("PRAGMA query_only = 1")  # a file that cannot be written
    assert "cat" in m.recall("cat")
    m.system.limbo.store.core.db.execute("PRAGMA query_only = 0")
    holder.close()
    m.close()


def test_the_queue_is_bounded(tmp_path, monkeypatch):
    m, path = two_turns(tmp_path)
    core = m.system.limbo.store.core
    monkeypatch.setattr(sqlite_store, "LOG_BATCH", 10)
    for _ in range(20):
        m.recall("cat")
        assert len(core.pending_access) < 10
    assert rows(path) >= 20
    core.db.execute("PRAGMA query_only = 1")
    monkeypatch.setattr(sqlite_store, "LOG_CAP", 25)
    for _ in range(30):
        m.recall("cat")
    assert len(core.pending_access) <= 25
    core.db.execute("PRAGMA query_only = 0")
    m.close()


def test_a_failed_read_logs_nothing_and_a_rolled_back_write_keeps_the_queue(tmp_path):
    m, path = two_turns(tmp_path)
    store = m.system.limbo.store
    store.log_access(["s0:00000"], AccessReason.READ)
    with pytest.raises(RuntimeError), store.op(snapshot=True):
        store.log_access(["s0:00001"], AccessReason.READ)
        raise RuntimeError
    with pytest.raises(RuntimeError), store.tx():
        store.log_access(["s0:00001"], AccessReason.READ)
        raise RuntimeError
    m.close()
    assert rows(path, "s0:00000") == 1 and rows(path, "s0:00001") == 0


@pytest.mark.parametrize("ending", ["pass", "del m; gc.collect()", "raise SystemExit(3)"])
def test_nothing_is_lost_without_close(tmp_path, ending):
    m, path = two_turns(tmp_path)
    m.close()
    code = ("import gc, sys\nfrom archive.vb7 import Archive\n"
            "m = Archive.open(sys.argv[1], config={'embedder': 'hashing'}, window=4096)\n"
            "m.recall('cat'); m.recall('cat')\n" + ending + "\n")
    done = subprocess.run([sys.executable, "-c", code, path], capture_output=True, text=True, timeout=60)
    assert done.returncode in (0, 3) and not done.stderr
    assert rows(path, "s0:00000") == 2


def test_a_full_batch_is_written_at_the_end_of_the_recall(tmp_path, monkeypatch):
    m, path = two_turns(tmp_path)
    core = m.system.limbo.store.core
    monkeypatch.setattr(sqlite_store, "LOG_BATCH", 3)
    for queued in (1, 2, 0, 1):
        m.recall("cat")
        assert len(core.pending_access) == queued
    assert rows(path, "s0:00000") == 3 and len(m.system.limbo.store.access_history("s0:00000")) == 4
    m.close()


# ------------------------------------------------------------ what a late writer may not bring back
def test_a_queued_date_of_an_edited_turn_is_not_written(tmp_path):
    cfg = {"compact_pack": True, "resolve_dates": False}
    m = opened(tmp_path, **cfg)
    m.add_session("2023-05-08", [("Ada", "the zanzibar cat came yesterday")], sid="s0")
    path = str(tmp_path / "m.db")
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    assert "zanzibar" in m.recall("cat")  # its dated text stays queued
    core = m.system.limbo.store.core
    assert core.pending_dates
    holder.execute("ROLLBACK")
    code = ("import sys\nfrom archive.vb7 import Archive\n"
            "m = Archive.open(sys.argv[1], config={'embedder': 'hashing', 'compact_pack': True, "
            "'resolve_dates': False}, window=4096)\nm.edit('s0:00000', 'the quokka cat came yesterday')\nm.close()\n")
    subprocess.run([sys.executable, "-c", code, path], check=True, timeout=60)
    m.add_session("2023-05-09", [("Ada", "the dog")], sid="s1")  # this write takes the queue along
    kept = holder.execute("SELECT COALESCE(text, '') FROM node_dates").fetchall()
    assert not any("zanzibar" in t for (t,) in kept)
    out = m.recall("cat")
    assert "quokka" in out and "zanzibar" not in out
    holder.close()
    m.close()


@pytest.mark.parametrize("compact", [False, True])
def test_a_connection_in_use_forgets_when_it_is_done(tmp_path, compact):
    m, other, mark = marked(tmp_path, compact, True)
    with other.system.limbo.store.op():
        for user in ("", "bob"):
            m.forget(ids=["s0:00000", "s0:00001"], user=user)
        assert holders(mark)
    assert holders(mark) == []
    other.close()
    m.close()


@pytest.mark.parametrize("on_file", [True, False])
@pytest.mark.parametrize("who", ["file", "user"])
def test_deleted_file_text_leaves_the_ram(tmp_path, who, on_file):
    mark = "".join(["Zqx", "marker"])
    cfg = {"files": True, "files_text": True}
    m = opened(tmp_path if on_file else None, 8192, **cfg)
    note = tmp_path / "note.txt"
    note.write_text(f"the cat flap code is {mark}", encoding="utf-8")
    fid = m.for_user("bob").add_file(note, date="2023-01-10")
    other = opened(tmp_path, 8192, **cfg) if on_file else None
    for mem in filter(None, (m, other)):
        assert mark in mem.recall("What is the cat flap code?", user="bob")
    idle(m, other)
    assert holders(mark)
    if who == "file":
        m.forget(file=fid, user="bob")
    else:
        m.forget(user="bob")
    assert holders(mark) == []
    if other:
        other.close()
    m.close()


def test_writing_the_log_leaves_other_connections_caches(tmp_path):
    m, path = two_turns(tmp_path)
    other = opened(tmp_path)
    other.recall("cat")
    core, theirs = m.system.limbo.store.core, other.system.limbo.store
    packed = theirs._packed
    assert packed
    m.recall("cat")
    before = rows(path)
    core.flush(1.0)
    assert rows(path) > before
    other.recall("cat")
    assert theirs._packed is packed
    other.close()
    m.close()


def test_a_write_takes_the_whole_queue(tmp_path):
    m, path = two_turns(tmp_path)
    core = m.system.limbo.store.core
    for _ in range(8):
        m.recall("cat")
    assert len(core.pending_access) == 8 and rows(path) == 0
    m.add_session("2023-05-09", [("Ada", "the dog")], sid="s1")
    assert not core.pending_access and rows(path, "s0:00000") == 8
    m.close()
