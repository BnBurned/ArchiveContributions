import sqlite3
from datetime import UTC, datetime

import numpy as np
import pytest

from archive.contracts import AccessReason, Edge, Episode, Node, NodeKind
from archive.embed import HashingEmbedder
from archive.errors import ConfigError, EmbedderMismatch, NotFound
from archive.ltm.sqlite_store import SQLiteLTM, from_us, to_us

EMB = HashingEmbedder(dim=16)


def _store(path, clock):
    return SQLiteLTM(path, EMB.embedder_id, clock=clock)


def test_time_roundtrip_microseconds():
    for dt in (
        datetime(2026, 1, 1, tzinfo=UTC),
        datetime(2026, 1, 1, 0, 0, 0, 500_000, tzinfo=UTC),
        datetime(1969, 12, 31, 23, 59, 59, 1, tzinfo=UTC),
    ):
        assert from_us(to_us(dt)) == dt
    assert to_us(datetime(2026, 1, 1)) == to_us(datetime(2026, 1, 1, tzinfo=UTC))


def test_memory_path_and_wal(tmp_path, clock):
    s = SQLiteLTM(":memory:", EMB.embedder_id, clock=clock)
    s.add_node(Node("a", NodeKind.CONCEPT, "a"))
    assert s.count_nodes() == 1
    s.close()
    f = _store(tmp_path / "w.sqlite3", clock)
    assert f._db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    f.close()


def test_failed_write_leaves_nothing(tmp_path, clock):
    s = _store(tmp_path / "r.sqlite3", clock)
    s.add_node(Node("a", NodeKind.CONCEPT, "a"))
    with pytest.raises(NotFound):
        s.add_edge(Edge("e1", "a", "ghost", "r"))
    assert s._db.execute("SELECT count(*) FROM edges").fetchone()[0] == 0
    with pytest.raises(NotFound):
        s.log_access(["a", "ghost"], AccessReason.READ)
    assert s.access_history("a") == []
    s.add_node(Node("c", NodeKind.CONCEPT, "c"), EMB.embed(["c"])[0])
    with pytest.raises(EmbedderMismatch):
        s.add_node(Node("b", NodeKind.CONCEPT, "b"), np.ones(3, dtype=np.float32))
    assert s.get_node("b") is None
    with pytest.raises(EmbedderMismatch):
        s.update_node("c", text="x", vector=np.ones(5, dtype=np.float32))
    assert len(s.node_history("c")) == 1
    s.close()


def test_schema_version_guard(tmp_path, clock):
    path = tmp_path / "v.sqlite3"
    _store(path, clock).close()
    db = sqlite3.connect(path)
    db.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    db.commit()
    db.close()
    with pytest.raises(ConfigError):
        _store(path, clock)


def test_dim_persisted(tmp_path, clock):
    path = tmp_path / "d.sqlite3"
    s = _store(path, clock)
    s.add_node(Node("a", NodeKind.CONCEPT, "a"), EMB.embed(["a"])[0])
    s.close()
    s2 = _store(path, clock)
    with pytest.raises(EmbedderMismatch):
        s2.add_node(Node("b", NodeKind.CONCEPT, "b"), np.ones(4, dtype=np.float32) / 2)
    s2.close()


def test_reopen_every_table(tmp_path, clock):
    path = tmp_path / "p.sqlite3"
    s = _store(path, clock)
    s.add_node(Node("a", NodeKind.SKILL, "ışık", "kalibrasyon", "tr", {"k": 1}),
               EMB.embed(["ışık"])[0])  # fmt: skip
    s.add_node(Node("b", NodeKind.ENTITY, "b"))
    s.add_edge(Edge("e1", "a", "b", "kullanır", 0.4, {"src": "test"}))
    s.add_edge(Edge("e2", "b", "a", "x"))
    s.close_edge("e2")
    s.add_episode(Episode("p1", "user", "IŞIK bozuk", "t1", mentions=("a", "b"), attrs={"n": 2}))
    s.log_access(["a"], AccessReason.FOCUS, "t1")
    s.close()

    s = _store(path, clock)
    a = s.get_node("a")
    assert (a.kind, a.lang, a.attrs, a.text) == (NodeKind.SKILL, "tr", {"k": 1}, "kalibrasyon")
    assert [(e.id, e.relation, e.weight, e.attrs) for e in s.edges_of("a")] == [
        ("e1", "kullanır", 0.4, {"src": "test"})
    ]
    ep = s.get_episode("p1")
    assert ep.mentions == ("a", "b") and ep.attrs == {"n": 2} and ep.task_id == "t1"
    assert [h.id for h in s.episode_search("ışık", 3)] == ["p1"]
    assert s.access_history("a")[0].reason == AccessReason.FOCUS
    assert s.get_vector("a").shape == (16,)
    assert s.get_vector("a").dtype == np.float32
    s.close()


def test_fts_query_escaping(tmp_path, clock):
    s = _store(tmp_path / "q.sqlite3", clock)
    s.add_node(Node("a", NodeKind.CONCEPT, 'say "hi" AND OR NOT'))
    assert [h.id for h in s.text_search('"hi" OR', 3)] == ["a"]
    assert s.text_search("*", 3) == []
    s.close()


def test_knn_cache_invalidated(tmp_path, clock):
    s = _store(tmp_path / "k.sqlite3", clock)
    s.add_node(Node("a", NodeKind.CONCEPT, "alpha"), EMB.embed(["alpha"])[0])
    assert [h.id for h in s.knn(EMB.embed(["beta"])[0], 1)] == ["a"]
    s.add_node(Node("b", NodeKind.CONCEPT, "beta"), EMB.embed(["beta"])[0])
    assert [h.id for h in s.knn(EMB.embed(["beta"])[0], 1)] == ["b"]
    s.update_node("b", text="gamma", vector=EMB.embed(["gamma"])[0])
    assert s.knn(EMB.embed(["gamma"])[0], 1)[0].id == "b"
    s.close()
