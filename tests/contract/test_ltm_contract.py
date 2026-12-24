"""LongTermStore contract. Every store implementation must pass this file.

Stores under test: InMemoryLTM (always) and SQLiteLTM (once
archive.ltm.sqlite_store exists). Add a new store to STORES.
"""

from datetime import timedelta

import numpy as np
import pytest

from archive.contracts import (
    AccessReason,
    Edge,
    Episode,
    LongTermStore,
    Node,
    NodeKind,
)
from archive.embed import HashingEmbedder
from archive.errors import DuplicateId, EmbedderMismatch, NotFound
from archive.ltm import InMemoryLTM

EMB = HashingEmbedder(dim=32)


def _sqlite(path, embedder_id, clock):
    mod = pytest.importorskip("archive.ltm.sqlite_store")
    return mod.SQLiteLTM(path, embedder_id, clock=clock)


STORES = {
    "memory": lambda tmp_path, eid, clock: InMemoryLTM(eid, clock),
    "sqlite": lambda tmp_path, eid, clock: _sqlite(tmp_path / "ltm.sqlite3", eid, clock),
}


@pytest.fixture(params=sorted(STORES))
def store(request, tmp_path, clock) -> LongTermStore:
    s = STORES[request.param](tmp_path, EMB.embedder_id, clock)
    yield s
    s.close()


def vec(text: str) -> np.ndarray:
    return EMB.embed([text])[0]


def add(store, node_id, label, text="", kind=NodeKind.CONCEPT, lang="en"):
    n = Node(node_id, kind, label, text, lang=lang)
    return store.add_node(n, vec(n.embed_text()))


# ------------------------------------------------------------------- nodes
def test_protocol(store):
    assert isinstance(store, LongTermStore)
    assert store.embedder_id == EMB.embedder_id


def test_add_get_node(store):
    stored = add(store, "n1", "Ayşe", "lives in İzmir", NodeKind.ENTITY, "tr")
    assert stored.version == 1 and stored.valid_from is not None and stored.valid_to is None
    got = store.get_node("n1")
    assert got == stored
    assert got.kind is NodeKind.ENTITY or got.kind == "entity"
    assert store.get_node("missing") is None
    assert store.count_nodes() == 1


def test_attrs_roundtrip(store):
    store.add_node(Node("n1", NodeKind.FACT, "x", attrs={"a": [1, 2], "b": "ş"}))
    assert store.get_node("n1").attrs == {"a": [1, 2], "b": "ş"}


def test_duplicate_node(store):
    add(store, "n1", "a")
    with pytest.raises(DuplicateId):
        add(store, "n1", "b")


def test_get_nodes_order_and_missing(store):
    for i in ("a", "b", "c"):
        add(store, i, i)
    assert [n.id for n in store.get_nodes(["c", "zz", "a"])] == ["c", "a"]


def test_node_ids_and_kinds(store):
    add(store, "b", "b", kind=NodeKind.SKILL)
    add(store, "a", "a", kind=NodeKind.ENTITY)
    assert store.node_ids() == ["a", "b"]
    assert store.node_ids([NodeKind.SKILL]) == ["b"]


def test_update_versions_never_overwrite(store):
    v1 = add(store, "n1", "Ayşe", "lives in İzmir")
    v2 = store.update_node("n1", text="lives in Ankara", vector=vec("Ayşe lives in Ankara"))
    assert v2.version == 2 and v2.label == "Ayşe" and v2.text == "lives in Ankara"
    hist = store.node_history("n1")
    assert [n.version for n in hist] == [1, 2]
    assert hist[0].text == "lives in İzmir" and hist[0].valid_to == v2.valid_from
    assert store.get_node("n1") == v2
    assert store.get_node("n1", as_of=v1.valid_from).text == "lives in İzmir"
    assert store.get_node("n1", as_of=v2.valid_from).text == "lives in Ankara"
    assert store.get_node("n1", as_of=v1.valid_from - timedelta(seconds=10)) is None
    assert store.count_nodes() == 1
    with pytest.raises(NotFound):
        store.update_node("nope", text="x")


def test_update_keeps_vector_when_not_given(store):
    add(store, "n1", "alpha")
    before = store.get_vector("n1")
    store.update_node("n1", label="beta")
    assert np.allclose(store.get_vector("n1"), before)


# ------------------------------------------------------------------- edges
def test_edges(store):
    for i in ("a", "b", "c"):
        add(store, i, i)
    e1 = store.add_edge(Edge("e1", "a", "b", "uses", 0.8))
    store.add_edge(Edge("e2", "c", "a", "kullanır"))
    assert e1.valid_from is not None and e1.valid_to is None
    assert [e.id for e in store.edges_of("a", "out")] == ["e1"]
    assert [e.id for e in store.edges_of("a", "in")] == ["e2"]
    assert [e.id for e in store.edges_of("a")] == ["e1", "e2"]
    assert store.edges_of("a")[1].relation == "kullanır"
    assert store.degree("a") == 2
    store.close_edge("e1")
    store.close_edge("e1")  # idempotent
    assert [e.id for e in store.edges_of("a")] == ["e2"]
    assert store.degree("b") == 0
    with pytest.raises(ValueError):
        store.edges_of("a", "sideways")


def test_edge_errors(store):
    add(store, "a", "a")
    with pytest.raises(NotFound):
        store.add_edge(Edge("e1", "a", "missing", "r"))
    add(store, "b", "b")
    store.add_edge(Edge("e1", "a", "b", "r"))
    with pytest.raises(DuplicateId):
        store.add_edge(Edge("e1", "a", "b", "r"))
    with pytest.raises(ValueError):
        store.add_edge(Edge("e2", "a", "b", "r", weight=0))
    with pytest.raises(NotFound):
        store.close_edge("nope")


# ---------------------------------------------------------- vectors, search
def test_knn(store):
    add(store, "a", "python testing with pytest")
    add(store, "b", "python packaging with pip")
    add(store, "c", "Ankara kebap restoranı", kind=NodeKind.ENTITY)
    store.add_node(Node("novec", NodeKind.CONCEPT, "python testing with pytest"))
    hits = store.knn(vec("python testing with pytest"), 2)
    assert [h.id for h in hits] == ["a", "b"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-4) and hits[0].score >= hits[1].score
    assert [h.id for h in store.knn(vec("x"), 5, kinds=[NodeKind.ENTITY])] == ["c"]
    assert "a" not in [h.id for h in store.knn(vec("python testing"), 3, exclude=["a"])]
    assert store.knn(vec("x"), 0) == []
    assert np.allclose(store.get_vector("a"), vec("python testing with pytest"), atol=1e-6)
    assert store.get_vector("novec") is None


def test_knn_dim_mismatch(store):
    add(store, "a", "x")
    with pytest.raises(EmbedderMismatch):
        store.knn(np.ones(7, dtype=np.float32) / 7**0.5, 1)


def test_text_search_turkish_fold(store):
    add(store, "a", "İSTANBUL ofisi", lang="tr")
    add(store, "b", "Ankara ofisi", lang="tr")
    add(store, "c", "unrelated", "nothing here")
    hits = store.text_search("istanbul", 5)
    assert [h.id for h in hits] == ["a"]
    assert all(h.score > 0 for h in hits)
    both = store.text_search("ofisi", 5)
    assert {h.id for h in both} == {"a", "b"}
    assert [h.score for h in both] == sorted((h.score for h in both), reverse=True)
    assert store.text_search("", 5) == []
    assert store.text_search("ofisi", 5, kinds=[NodeKind.SKILL]) == []


def test_text_search_uses_current_version(store):
    add(store, "a", "eski", "old words")
    store.update_node("a", label="yeni", text="fresh words")
    assert store.text_search("eski", 5) == []
    assert [h.id for h in store.text_search("fresh", 5)] == ["a"]


# --------------------------------------------------------- episodes, access
def test_episodes(store):
    e1 = store.add_episode(Episode("p1", "user", "merhaba", task_id="t1", mentions=("a",)))
    store.add_episode(Episode("p2", "assistant", "hi", task_id="t1"))
    store.add_episode(Episode("p3", "user", "other", task_id="t2"))
    assert e1.occurred_at is not None and e1.mentions == ("a",)
    assert [e.id for e in store.episodes()] == ["p1", "p2", "p3"]
    assert [e.id for e in store.episodes(task_id="t1")] == ["p1", "p2"]
    assert [e.id for e in store.episodes(limit=2)] == ["p2", "p3"]
    assert store.episodes(limit=0) == []
    assert [e.id for e in store.episodes(since=e1.occurred_at + timedelta(seconds=0.5))] == [
        "p2",
        "p3",
    ]
    with pytest.raises(DuplicateId):
        store.add_episode(Episode("p1", "user", "again"))
    assert store.get_episode("p3").content == "other"
    assert store.get_episode("nope") is None


def test_episode_search(store):
    store.add_episode(Episode("p1", "user", "IŞIK deploy'u bozdu", task_id="t1"))
    store.add_episode(Episode("p2", "user", "lunch plans"))
    hits = store.episode_search("ışık", 5)
    assert [h.id for h in hits] == ["p1"] and hits[0].score > 0
    assert store.episode_search("", 5) == []
    assert store.episode_search("nothing-matches", 5) == []


def test_access_log(store):
    add(store, "a", "a")
    add(store, "b", "b")
    store.log_access(["a", "b"], AccessReason.PRELOAD, task_id="t1")
    store.log_access(["a"], AccessReason.SEARCH)
    hist = store.access_history("a")
    assert [(h.reason, h.task_id) for h in hist] == [
        (AccessReason.PRELOAD, "t1"),
        (AccessReason.SEARCH, None),
    ]
    assert hist[0].at <= hist[1].at
    assert store.access_history("never") == []
    with pytest.raises(NotFound):
        store.log_access(["ghost"], AccessReason.READ)


# ------------------------------------------------------- sqlite persistence
def test_sqlite_persists_and_checks_embedder(tmp_path, clock):
    path = tmp_path / "p.sqlite3"
    s = _sqlite(path, EMB.embedder_id, clock)
    add(s, "a", "kalıcı", "persisted node")
    s.add_node(Node("b", NodeKind.ENTITY, "b"))
    s.add_edge(Edge("e1", "a", "b", "uses"))
    s.add_episode(Episode("p1", "user", "hello", mentions=("a",)))
    s.log_access(["a"], AccessReason.READ)
    s.update_node("a", text="persisted node v2")
    s.close()

    s2 = _sqlite(path, EMB.embedder_id, clock)
    assert s2.get_node("a").text == "persisted node v2"
    assert len(s2.node_history("a")) == 2
    assert [e.id for e in s2.edges_of("a")] == ["e1"]
    assert s2.episodes()[0].mentions == ("a",)
    assert len(s2.access_history("a")) == 1
    assert [h.id for h in s2.knn(vec("kalıcı: persisted node"), 1)] == ["a"]
    assert [h.id for h in s2.text_search("kalici", 3)] == ["a"]
    s2.close()

    with pytest.raises(EmbedderMismatch):
        _sqlite(path, "other@v1:32", clock)
