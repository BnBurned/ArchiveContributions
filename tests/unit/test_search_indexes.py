"""Search indexes and read caches (T-110) return what brute force returns.

knn, text_search, edges_of, get_node and get_vector are served from caches in
both stores. Each test compares against a from-scratch computation, including
after writes made once the caches are warm, and with ties and filters.
"""

import math
from collections import Counter

import numpy as np
import pytest

from archive.casefold import tokens
from archive.contracts import Edge, Node, NodeKind, ScoredId
from archive.ltm import InMemoryLTM
from archive.ltm.memory_store import top_k
from archive.ltm.sqlite_store import SQLiteLTM

KINDS = (NodeKind.MEMORY, NodeKind.CONCEPT, NodeKind.SKILL)
WORDS = [
    "istanbul",
    "ankara",
    "kahve",
    "tea",
    "pytest",
    "ışık",
    "IŞIK",
    "release",
    "graph",
    "limbo",
]


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path, clock):
    s = (
        InMemoryLTM("e", clock)
        if request.param == "memory"
        else SQLiteLTM(tmp_path / "s.sqlite3", "e", clock=clock)
    )
    yield s
    s.close()


def _fill(store, n=60, seed=0):
    rng = np.random.default_rng(seed)
    vecs = {}
    for i in range(n):
        words = rng.choice(WORDS, size=int(rng.integers(1, 6)))
        v = rng.normal(size=8).astype(np.float32)
        if i % 7 == 0 and i:  # exact duplicates force score ties
            v = vecs[f"n{i - 7:03d}"]
        vecs[f"n{i:03d}"] = v
        store.add_node(Node(f"n{i:03d}", KINDS[i % 3], words[0], " ".join(words)), v)
    return vecs


def _brute_knn(store, vecs, q, k, kinds=None, exclude=()):
    # the pre-index algorithm: score every vector with one matrix product, sort all
    ids = sorted(vecs)
    scores = np.stack([vecs[i] for i in ids]) @ q
    hits = [
        ScoredId(i, float(s))
        for i, s in zip(ids, scores, strict=True)
        if i not in exclude and (kinds is None or store.get_node(i).kind in kinds)
    ]
    hits.sort(key=lambda h: (-h.score, h.id))
    return hits[:k]


def test_top_k_breaks_ties_by_id():
    ids = ["a", "b", "c", "d", "e"]
    scores = np.array([0.5, 0.9, 0.5, 0.9, 0.5], dtype=np.float32)
    got = top_k(ids, scores, np.arange(5), 3)
    assert [h.id for h in got] == ["b", "d", "a"]
    assert top_k(ids, scores, np.arange(5), 0) == []
    assert [h.id for h in top_k(ids, scores, np.array([0, 2]), 9)] == ["a", "c"]


@pytest.mark.parametrize("k", [1, 5, 17, 100])
def test_knn_matches_brute_force(store, k):
    vecs = _fill(store)
    rng = np.random.default_rng(1)
    for _ in range(5):
        q = rng.normal(size=8).astype(np.float32)
        assert store.knn(q, k) == _brute_knn(store, vecs, q, k)
        kinds = (NodeKind.MEMORY, NodeKind.SKILL)
        assert store.knn(q, k, kinds=kinds) == _brute_knn(store, vecs, q, k, kinds)
        ex = {"n000", "n007", "n014", "missing"}
        assert store.knn(q, k, kinds=kinds, exclude=ex) == _brute_knn(store, vecs, q, k, kinds, ex)


def test_knn_sees_writes_after_warm_cache(store):
    vecs = _fill(store, 30)
    q = np.ones(8, dtype=np.float32)
    store.knn(q, 5, kinds=[NodeKind.MEMORY])  # warm matrix and mask
    v = np.full(8, 3.0, dtype=np.float32)
    store.add_node(Node("z-new", NodeKind.MEMORY, "new"), v)
    vecs["z-new"] = v
    assert store.knn(q, 5, kinds=[NodeKind.MEMORY])[0].id == "z-new"
    store.update_node("n003", vector=-v)
    vecs["n003"] = -v
    assert store.knn(q, 40) == _brute_knn(store, vecs, q, 40)


def test_get_vector_is_a_copy(store):
    _fill(store, 10)
    store.knn(np.ones(8, dtype=np.float32), 3)  # sqlite now serves vectors from its matrix
    v = store.get_vector("n001")
    before = np.array(v, copy=True)
    v[:] = 99.0
    assert np.array_equal(store.get_vector("n001"), before)


def _brute_text(store, query, k, kinds=None):
    q = set(tokens(query))
    docs = {}
    for i in store.node_ids():
        n = store.get_node(i)
        if kinds is None or n.kind in kinds:
            docs[i] = Counter(tokens(f"{n.label} {n.label} {n.text}"))
    df = Counter(t for c in docs.values() for t in q if t in c)
    hits = []
    for i, c in docs.items():
        length = sum(c.values()) or 1
        s = sum((c[t] / length) * math.log(1 + len(docs) / df[t]) for t in q if t in c)
        if s > 0:
            hits.append(ScoredId(i, s))
    hits.sort(key=lambda h: (-h.score, h.id))
    return hits[:k]


def test_memory_text_search_matches_brute_force(clock):
    store = InMemoryLTM("e", clock)
    _fill(store)
    queries = ["istanbul kahve", "IŞIK", "pytest release graph", "nothing-here", "limbo LİMBO"]
    for query in queries:
        for kinds in (None, (NodeKind.SKILL,), (NodeKind.MEMORY, NodeKind.CONCEPT)):
            assert store.text_search(query, 7, kinds) == _brute_text(store, query, 7, kinds)
    store.update_node("n005", text="ankara ankara ankara")  # reindexed, old tokens dropped
    store.update_node("n006", label="kahve")
    for query in [*queries, "ankara"]:
        assert store.text_search(query, 60) == _brute_text(store, query, 60)


def test_sqlite_text_search_kind_filter_sees_new_nodes(tmp_path, clock):
    store = SQLiteLTM(tmp_path / "s.sqlite3", "e", clock=clock)
    store.add_node(Node("a", NodeKind.SKILL, "kahve"), None)
    assert [h.id for h in store.text_search("kahve", 5, [NodeKind.SKILL])] == ["a"]
    store.add_node(Node("b", NodeKind.SKILL, "kahve kahve"), None)
    assert {h.id for h in store.text_search("kahve", 5, [NodeKind.SKILL])} == {"a", "b"}
    assert store.text_search("kahve", 5, [NodeKind.TASK]) == []
    store.close()


def test_edges_and_degree_follow_writes(store):
    for i in "abcd":
        store.add_node(Node(i, NodeKind.CONCEPT, i), None)
    store.add_edge(Edge("e2", "a", "b", "uses"))
    assert [e.id for e in store.edges_of("a")] == ["e2"] and store.degree("b") == 1  # warm
    store.add_edge(Edge("e1", "c", "a", "needs"))
    store.add_edge(Edge("e3", "a", "a", "self"))
    assert [e.id for e in store.edges_of("a")] == ["e1", "e2", "e3"]
    assert [e.id for e in store.edges_of("a", "out")] == ["e2", "e3"]
    assert [e.id for e in store.edges_of("a", "in")] == ["e1", "e3"]
    assert store.degree("a") == 3
    store.close_edge("e2")
    assert [e.id for e in store.edges_of("a")] == ["e1", "e3"]
    assert store.edges_of("b") == [] and store.degree("b") == 0
    got = store.edges_of("a")
    got.clear()  # callers may mutate the list they get
    assert store.degree("a") == 2


def test_sqlite_node_cache_follows_updates(tmp_path, clock):
    store = SQLiteLTM(tmp_path / "s.sqlite3", "e", clock=clock)
    store.add_node(Node("a", NodeKind.CONCEPT, "old", "t"), None)
    assert store.get_node("a").label == "old"
    assert store.get_nodes(["a", "x"])[0].label == "old"
    store.update_node("a", label="new")
    assert store.get_node("a").label == "new" and store.get_node("a").version == 2
    assert store.get_nodes(["a"])[0].label == "new"
    assert [n.label for n in store.node_history("a")] == ["old", "new"]
    store.close()
    reopened = SQLiteLTM(tmp_path / "s.sqlite3", "e", clock=clock)
    assert reopened.get_node("a").label == "new"
    reopened.close()


def test_knn_score_does_not_depend_on_filters(store):
    """Every node is scored against the same cached matrix, so its score is a
    function of node and query only, bit for bit. (Before T-110 the filtered rows
    were re-stacked per call and float32 BLAS rounding moved with the row set.)"""
    _fill(store, 300, seed=3)
    q = np.random.default_rng(4).normal(size=8).astype(np.float32)
    full = {h.id: h.score for h in store.knn(q, 300)}
    for kinds in ([NodeKind.MEMORY], [NodeKind.SKILL, NodeKind.CONCEPT]):
        for h in store.knn(q, 300, kinds=kinds, exclude={"n001", "n150"}):
            assert h.score == full[h.id]
