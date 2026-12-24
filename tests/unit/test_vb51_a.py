"""vB5.1: the RAM word index and read caches kept across writes change no result."""

import gc
import os
import random
import subprocess
import sys
import threading

import numpy as np
import pytest

from archive.contracts import Edge, Node, NodeKind
from archive.ltm import sqlite_store
from archive.ltm.sqlite_store import SQLiteLTM
from archive.ltm.wordindex import WordIndex
from archive.vb7 import Archive

NANO = {"embedder": "hashing", "resolve_dates": False}
HERE = os.path.dirname(os.path.abspath(__file__))


def _env():
    return {**os.environ, "PYTHONPATH": os.pathsep.join([os.getcwd(), HERE, *sys.path])}

SWITCHES = [(True, True), (True, False), (False, True), (False, False)]
WORDS = [
    "kedi", "KEDİ", "Kedi'nin", "IŞIK", "ışık", "şoför", "ağaç", "Ünlü", "çay", "2023", "v4.3", "a_b",
    "a__b", "_x_", "_", "__", "snake_case_name", "case", "snake", "don't", "cat", "cats", "x" * 40,
    "👍", "ok👍ok", "👨‍👩‍👧", "😀kedi", "🥲", "q̇x", "é", "é", "cafe\u0301s", "ǰ", "ß", "ﬁsh",
    "a\ue000b", "a\u0345b", "z\u20ddz", "हिन्दी", "ไทย", "Ꭰꭰ", "½", "²x", "Ⅻ", "𝔘nicode", "w\U0001fae9w",
    "nul\x00byte", "mid·dot", "a\u200db", "l\u02bcx",
]
KINDS = [None, [NodeKind.MEMORY], [NodeKind.FACT], [NodeKind.MEMORY, NodeKind.CONCEPT], []]


def rand_text(r, n=None):
    sep = [" ", " ", " ", ", ", "-", "'", ".", "_", "/", "👍"]
    out = ""
    for _ in range(r.randint(0, 12) if n is None else n):
        out += r.choice(WORDS) + r.choice(sep)
    return out


def vec(r):
    v = np.array([r.gauss(0, 1) for _ in range(16)], dtype=np.float32)
    return v / np.linalg.norm(v)


def queries(r, n=12):
    return [rand_text(r, r.randint(1, 5)) for _ in range(n)] + ["_", "__ kedi", "a_b", "kedi", ""]


def snapshot_of(st, seed):
    """Every read of one view, in a comparable form."""
    r = random.Random(seed)
    out = []
    ids = st.node_ids()
    out.append(("ids", ids, [st.node_ids([NodeKind.MEMORY, NodeKind.FACT]), st.node_ids([])]))
    for q in queries(r):
        kinds = r.choice(KINDS)
        k = r.choice([0, 1, 3, 10, 1000])
        out.append(("text", q, k, st.text_search(q, k, kinds)))
    for _ in range(6):
        kinds = r.choice(KINDS)
        out.append(("knn", st.knn(vec(r), r.choice([1, 5, 1000]), kinds, r.sample(ids, min(3, len(ids))))))
    some = r.sample(ids, min(8, len(ids))) + ["missing"]
    out.append(("nodes", st.get_nodes(some)))
    out.append(("edges", [(i, st.edges_of(i), st.edges_of(i, "out"), st.degree(i)) for i in some]))
    out.append(("vectors", [None if (v := st.get_vector(i)) is None else v.tobytes() for i in some]))
    raw = getattr(st, "_r", st)
    out.append(("df", [raw.doc_freq(t, r.choice(KINDS)) for t in ("kedi", "a", "a_b", "_", "cat", "yok")]))
    return out


def open_store(path, ram=False, keep=False, user=""):
    base = SQLiteLTM(path, "t")
    base.set_cache(ram_index=ram, keep=keep)
    return base if user == "" else base.view_for(user)


@pytest.fixture(params=[0, 16])
def rebuild(request, monkeypatch):
    """With 0 a lost index is built again at once, so writes are compared against the index.
    Yields the list of comparisons made on an index that had followed writes."""
    monkeypatch.setattr(sqlite_store, "REBUILD_AFTER", request.param)
    followed = []
    for name in ("add", "replace"):
        def note(self, *a, _orig=getattr(WordIndex, name)):
            self.followed = True
            _orig(self, *a)

        monkeypatch.setattr(WordIndex, name, note)
    yield followed


def note_index(view, followed):
    words = getattr(view, "_r", view)._words
    if words is not None and getattr(words, "followed", False):
        followed.append(1)


def assert_same(live, path, seed, followed=None):
    for user, view in live.items():
        fresh = open_store(path, user=user)
        got, want = snapshot_of(view, seed), snapshot_of(fresh, seed)
        if followed is not None:
            note_index(view, followed)
        for a, b in zip(got, want, strict=True):
            assert a == b, (user, a, b)
        fresh.close()


class Writer:
    """Random writes through the store API."""

    def __init__(self, seed):
        self.r = random.Random(seed)
        self.n = 0
        self.edges = []

    def node(self):
        self.n += 1
        nid = f"{self.r.choice('abms')}{self.r.randint(0, 999):03d}-{self.n}"
        kind = self.r.choice([NodeKind.MEMORY, NodeKind.MEMORY, NodeKind.FACT, NodeKind.CONCEPT])
        return Node(nid, kind, rand_text(self.r, 2), rand_text(self.r))

    def locked_step(self, st):
        """A step while other processes write: the ids it picks must still be there."""
        with st.tx():
            self.step(st)

    def step(self, st):
        r = self.r
        ids = st.node_ids()
        op = r.choices(
            ["add", "edge", "close", "update", "reindex", "rewrite", "purge", "purge_user", "tx", "fail"],
            [30, 14, 3, 6, 8, 4, 4, 1, 6, 4])[0]
        if op == "add" or not ids:
            st.add_node(self.node(), vec(r) if r.random() < 0.85 else None, index_extra=rand_text(r, 1))
        elif op == "edge":
            self.n += 1
            e = st.add_edge(Edge(f"e{r.randint(0, 99)}-{self.n}", r.choice(ids), r.choice(ids), "next", 0.5))
            self.edges.append(e.id)
        elif op == "close" and self.edges:
            try:
                st.close_edge(r.choice(self.edges))
            except KeyError:
                pass
            except Exception as exc:  # another user's edge
                assert type(exc).__name__ == "NotFound"
        elif op == "update":
            st.update_node(r.choice(ids), text=rand_text(r), vector=vec(r) if r.random() < 0.5 else None)
        elif op == "reindex":
            st.reindex_node(r.choice(ids), vec(r), rand_text(r, 2))
        elif op == "rewrite":
            st.rewrite_node(r.choice(ids), text=rand_text(r), vector=vec(r))
        elif op == "purge":
            st.purge_nodes(r.sample(ids, min(len(ids), r.randint(1, 3))))
        elif op == "purge_user" and r.random() < 0.5:
            st.purge_user()
        elif op == "tx":
            with st.tx():
                self.step(st)
                try:
                    with st.tx():
                        self.step(st)
                        st.text_search("kedi cat", 5)
                        if r.random() < 0.5:
                            raise RuntimeError
                except RuntimeError:
                    pass
                self.step(st)
        elif op == "fail":
            try:
                with st.tx():
                    self.step(st)
                    snapshot_of(st, 1)
                    raise RuntimeError
            except RuntimeError:
                pass


def test_word_index_equals_the_fts_path(tmp_path):
    p = str(tmp_path / "m.db")
    st = open_store(p, ram=True, keep=True)
    r = random.Random(3)
    w = Writer(3)
    for _ in range(250):
        st.add_node(w.node(), vec(r))
    for _ in range(60):  # exact ties
        st.add_node(Node(f"t{r.random()}", NodeKind.MEMORY, "", "kedi cat"), vec(r))
    st.text_search("kedi", 3)
    assert st._words is not None and st._words.risky  # the odd words take the FTS5 candidates
    for _ in range(250):  # the index grows one by one
        st.add_node(w.node(), vec(r))
    for seed in range(12):
        assert_same({"": st}, p, seed)
    plain = open_store(p)
    for q in WORDS:
        for k in (3, 2000):
            assert st.text_search(q, k) == plain.text_search(q, k), q


@pytest.mark.parametrize("ram,keep", SWITCHES)
def test_random_writes_by_several_users(tmp_path, rebuild, ram, keep):
    p = str(tmp_path / "m.db")
    base = open_store(p, ram, keep)
    live = {"": base, "u1": base.view_for("u1"), "u2": base.view_for("u2")}
    r = random.Random(f"{ram}{keep}")
    w = Writer(r.random())
    for i in range(260):
        user = r.choice(list(live))
        w.step(live[user])
        if r.random() < 0.3:
            live[r.choice(list(live))].text_search(rand_text(r, 2), 5)
        if r.random() < 0.02:
            live[r.choice(list(live))].drop_caches()
        if r.random() < 0.02:
            live[r.choice(list(live))].warm()
        if i % 9 == 0:
            assert_same(live, p, i, rebuild)
    assert_same(live, p, 999, rebuild)
    if ram and keep and not sqlite_store.REBUILD_AFTER:
        assert len(rebuild) > 10, len(rebuild)


def test_first_vector_of_the_file_and_two_views_of_one_user(tmp_path):
    p = str(tmp_path / "m.db")
    a = open_store(p, True, True)
    b, a2 = a.view_for("u"), a.view_for("")
    for v in (a, b, a2):
        v.warm()
    a.add_node(Node("x", NodeKind.MEMORY, "", "kedi one"), vec(random.Random(1)))
    with pytest.raises(Exception, match="dim"):
        b.add_node(Node("y", NodeKind.MEMORY, "", "two"), np.ones(3, dtype=np.float32))
    assert a2.text_search("kedi", 5) == a.text_search("kedi", 5) != []
    a2.purge_nodes(["x"])
    assert a.text_search("kedi", 5) == [] and a.knn(vec(random.Random(1)), 5) == []


def test_writes_keep_the_caches_of_both_users(tmp_path):
    p = str(tmp_path / "m.db")
    a = open_store(p, True, True)
    r = random.Random(5)
    b = a.view_for("u")
    for st in (a, b):
        for i in range(20):
            st.add_node(Node(f"n{i:02d}", NodeKind.MEMORY, "", "kedi"), vec(r))
        st.warm()
    words = (a._words, b._r._words)
    nodes = dict(a._node_cache)
    a.add_node(Node("m1", NodeKind.MEMORY, "", "new cat"), vec(r))
    a.add_edge(Edge("e1", "n00", "m1", "next", 0.5))
    a.reindex_node("n00", vec(r), "extra words")
    for st in (a, b):
        st.text_search("cat", 5)
        st.knn(vec(r), 3)
    assert (a._words, b._r._words) == words and a._words is not None
    assert all(a._node_cache[k] is v for k, v in nodes.items())
    assert_same({"": a, "u": b}, p, 1)


def test_without_keep_a_lost_index_waits_before_it_is_built_again(tmp_path):
    st = open_store(str(tmp_path / "m.db"), True, False)
    st.add_node(Node("a", NodeKind.MEMORY, "", "kedi"))
    st.text_search("kedi", 3)
    assert st._words is not None
    st.add_node(Node("b", NodeKind.MEMORY, "", "kedi"))
    assert [h.id for h in st.text_search("kedi", 3)] == ["a", "b"] and st._words is None
    for _ in range(sqlite_store.REBUILD_AFTER + 1):
        st.text_search("kedi", 3)
    assert st._words is not None
    st.drop_caches()
    st.text_search("kedi", 3)
    assert st._words is not None
    st.close()
    st.drop_caches()  # after close: nothing to do
    st.warm()


def test_with_keep_the_index_is_back_at_the_first_search_after_a_removal(tmp_path):
    st = open_store(str(tmp_path / "m.db"), True, True)
    for i in "ab":
        st.add_node(Node(i, NodeKind.MEMORY, "", "kedi"))
    st.text_search("kedi", 3)
    st.purge_nodes(["a"])
    assert [h.id for h in st.text_search("kedi", 3)] == ["b"] and st._words is not None


def test_rollback_leaves_nothing(tmp_path):
    p = str(tmp_path / "m.db")
    st = open_store(p, True, True)
    other = st.view_for("u")
    r = random.Random(2)
    st.add_node(Node("a", NodeKind.MEMORY, "", "kedi"), vec(r))
    st.warm()
    other.warm()
    for inner in (False, True):
        with pytest.raises(RuntimeError), st.tx():
            st.add_node(Node("zz", NodeKind.MEMORY, "", "ghostword"), vec(r))
            st.add_edge(Edge("e", "a", "zz", "next", 0.5))
            assert st.text_search("ghostword", 3)
            if inner:
                other.add_node(Node("q", NodeKind.MEMORY, "", "ghostword"), vec(r))
            raise RuntimeError
        assert st.text_search("ghostword", 3) == [] and st.edges_of("a") == []
        assert [h.id for h in st.knn(vec(r), 9)] == ["a"]
        assert not holds(st, "ghostword")
    with st.tx():
        with pytest.raises(RuntimeError), st.tx():
            st.add_node(Node("zz", NodeKind.MEMORY, "", "ghostword"), vec(r))
            raise RuntimeError
        st.add_node(Node("b", NodeKind.MEMORY, "", "cat"), vec(r))
    assert_same({"": st, "u": other}, p, 4)


def holds(view, word) -> bool:
    """Is `word` reachable in any RAM structure of the view's caches?"""
    seen, todo = set(), [getattr(view, "_r", view).__dict__]
    while todo:
        o = todo.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, str):
            if word in o.lower():
                return True
        elif isinstance(o, dict):
            todo.extend(o.keys())
            todo.extend(o.values())
        elif isinstance(o, (list, tuple, set, frozenset)):
            todo.extend(o)
        elif type(o).__module__.startswith("archive") and type(o).__name__ not in ("_Core", "SQLiteLTM"):
            todo.extend(gc.get_referents(o))
            todo.extend(getattr(o, s) for s in getattr(o, "__slots__", ()))
    return False


@pytest.mark.parametrize("ram", [True, False])
def test_forgotten_words_leave_every_cache(tmp_path, ram):
    p = str(tmp_path / "m.db")
    mem = Archive.open(p, config=NANO)
    mem.system.store.set_cache(ram_index=ram, keep=True)
    other = mem.system.store.view_for("")  # a second view of the same user
    other.set_cache(ram_index=ram, keep=True)
    mem.add_session("2023-05-08", [("Ada", "my cat sleeps"), ("Can", "the zyxwvsecret yesterday"),
                                   ("Ada", "nice")], sid="s")
    mem.system.store.warm()
    other.warm()
    other.text_search("zyxwvsecret", 3)
    mem.recall("zyxwvsecret")
    mem.system.store.doc_freq("zyxwvsecret")
    assert holds(mem.system.store, "zyxwvsecret")
    mem.edit("s:00001", "something else")
    for view in (mem.system.store, other):
        assert not holds(view, "zyxwvsecret")
    mem.add_turns("s", [("Can", "another qqsecret")])
    mem.system.store.warm()
    other.warm()
    mem.forget(text_match="qqsecret")
    mem.recall("qqsecret")
    for view in (mem.system.store, other):
        view.text_search("qqsecret", 3)
        assert not holds(view, "qqsecret")


@pytest.mark.parametrize("ram,keep", SWITCHES[:3])
def test_recall_text_is_the_same_with_the_switches(tmp_path, rebuild, ram, keep):
    """Two memories get the same writes and questions; only one has the switches on."""
    cfg = {"embedder": "hashing", "resolve_dates": True, "context_index": "prev"}
    pair = [Archive.open(str(tmp_path / f"{n}.db"), config=cfg, window=4096) for n in "ab"]
    r = random.Random(f"{ram}{keep}")
    vocab = ("cat bakery harbour piano mountain river lamp kedi ışık İstanbul snake_case don't "
             "yesterday Monday garden soup 2023 👍").split()
    say = lambda: (r.choice(["Ada", "Can"]), " ".join(r.choice(vocab) for _ in range(r.randint(2, 14))))
    view = lambda m, u: m if u is None else m.for_user(u)
    users, sids = [None, "u"], {None: [], "u": []}
    for u in users:
        view(pair[0], u).system.store.set_cache(ram_index=ram, keep=keep)

    def both(u, fn):
        a, b = (fn(view(m, u)) for m in pair)
        assert a == b, (u, a, b)
        return a

    for step in range(60):
        u = r.choice(users)
        op = r.choices(["session", "turns", "edit", "forget"], [3, 8, 2, 2])[0]
        if op == "session" or not sids[u]:
            sid = f"{r.randint(0, 99):02d}x{step}"
            date, turns = f"2023-0{r.randint(1, 9)}-11", [say() for _ in range(r.randint(1, 12))]
            both(u, lambda m: m.add_session(date, turns, sid=sid))
            sids[u].append(sid)
        elif op == "turns":
            sid, turns = r.choice(sids[u]), [say() for _ in range(r.randint(1, 3))]
            both(u, lambda m: m.add_turns(sid, turns))
        elif op == "edit":
            ids = view(pair[0], u).system.store.node_ids([NodeKind.MEMORY])
            if ids:
                nid, text = r.choice(ids).split("#")[0], say()[1]
                both(u, lambda m: m.edit(nid, text))
        else:
            sid = sids[u].pop(r.randrange(len(sids[u])))
            both(u, lambda m: m.forget(sid=sid)["nodes"])
        if step % 3 == 2:
            q = " ".join(r.choice(vocab) for _ in range(3)) + "?"
            for u2 in users:
                note_index(view(pair[0], u2).system.store, rebuild)
                both(u2, lambda m: m.recall(q))
                both(u2, lambda m: m.system.store.text_search(q, 20))
    for m, name in zip(pair, "cd", strict=True):
        m.reindex(str(tmp_path / f"{name}.db"), context_index="off").close()
    pair = [Archive.open(str(tmp_path / f"{n}.db"), window=4096) for n in "cd"]
    pair[0].system.store.set_cache(ram_index=ram, keep=keep)
    both(None, lambda m: m.recall("cat piano?"))
    if ram and keep and not sqlite_store.REBUILD_AFTER:
        assert len(rebuild) > 5, len(rebuild)


@pytest.mark.parametrize("ram,keep", SWITCHES[:3])
def test_writes_of_another_process_reset(tmp_path, rebuild, ram, keep):
    p = str(tmp_path / "m.db")
    st = open_store(p, ram, keep)
    r = random.Random(8)
    w = Writer(8)
    for _ in range(40):
        st.add_node(w.node(), vec(r))
    st.warm()
    code = (
        "import sys, random\n"
        "from test_vb51_a import Writer, open_store\n"
        f"st = open_store({p!r}); w = Writer(int(sys.argv[1])); w.n = 1000 * int(sys.argv[1])\n"
        "[w.locked_step(st) for _ in range(25)]\n"
    )
    for i in range(1, 4):
        subprocess.run([sys.executable, "-c", code, str(i)], check=True, env=_env())
        if i != 2:  # also: our own write right after theirs, before any read
            assert_same({"": st}, p, i)
        st.text_search("kedi", 3)
        for _ in range(8):
            w.step(st)
        assert_same({"": st}, p, 10 + i, rebuild)
    # both write at the same time
    proc = subprocess.Popen([sys.executable, "-c", code, "7"], env=_env())
    while proc.poll() is None:
        w.locked_step(st)
        st.text_search("kedi cat", 5)
    assert proc.returncode == 0
    assert_same({"": st}, p, 20)


def test_threads_write_read_and_drop(tmp_path, rebuild):
    p = str(tmp_path / "m.db")
    base = open_store(p, True, True)
    views = [base, base.view_for("u")]
    stop, errors = threading.Event(), []

    def guard(fn):
        def run():
            try:
                i = 0
                while not stop.is_set():
                    fn(i)
                    i += 1
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                stop.set()

        return threading.Thread(target=run)

    def write(n):
        st, w, r = views[n], Writer(n), random.Random(n)

        def one(i):
            w.n += 1
            w.step(st)
            if i > 120:
                stop.set()

        return one

    def read(i):
        st = views[i % 2]
        snapshot_of(st, i % 5) if i % 7 == 0 else (st.text_search("kedi cat", 5), st.knn(vec(random.Random(i)), 5))

    def drop(i):
        views[i % 2].drop_caches()
        stop.wait(0.003)
        if i % 5 == 0:
            views[i % 2].warm()

    ts = [guard(write(0)), guard(write(1)), guard(read), guard(read), guard(drop)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    assert not errors, errors
    assert_same({"": views[0], "u": views[1]}, p, 1)
