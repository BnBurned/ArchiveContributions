"""The compiled scoring (rust/src/score.rs) returns exactly what the Python code returns: ids,
scores, reasons, hops, backfill order and the packed memory."""

from __future__ import annotations

import gc
import itertools
import random
import weakref
import zlib
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from archive import native
from archive.contracts import Edge, LimboConfig, Node, NodeKind, Step, StepStatus, Task
from archive.limbo import limbo as L
from archive.limbo.limbo import Limbo
from archive.ltm.sqlite_store import SQLiteLTM
from archive.stm import ShortTermMemory

needs_native = pytest.mark.skipif(native.lib is None, reason="compiled part not built (or ARCHIVE_NATIVE=0)")

WORDS = ["rover", "wheel", "poster", "cook", "pasta", "hub", "layout", "violin", "cat", "piano", "tea", "map"]
PEOPLE = ["Ada Kaya", "Can Demir"]
QUERIES = ["rover wheel", "What did Ada cook?", "Can likes the violin", "tea map piano cat", "nothing here"]
CLOCK = lambda: datetime(2026, 1, 1, tzinfo=timezone.utc)  # noqa: E731


class TiedEmbedder:
    """Every text gets one of a few vectors: scores tie all the time. No model, fixed seeds."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.embedder_id = f"tied@t:{dim}"
        base = np.random.default_rng(dim).standard_normal((7, dim)).astype(np.float32)
        self.base = base / np.linalg.norm(base, axis=1, keepdims=True)

    def embed(self, texts):
        return np.stack([self.base[zlib.crc32(t.encode()) % len(self.base)] for t in texts])


class Random:
    """A SQLite store with random nodes and edges, and random writes to it."""

    def __init__(self, path, seed: int, dim: int, user: str = "", keep: bool = True) -> None:
        self.rng = random.Random(seed)
        self.emb = TiedEmbedder(dim)
        self.path, self.user, self.keep = str(path), user, keep
        self.serial = itertools.count()
        self.store = self.open()

    def open(self):
        raw = SQLiteLTM(self.path, self.emb.embedder_id, CLOCK)
        raw.set_cache(ram_index=self.keep, keep=self.keep)
        if not self.user:
            return raw
        view = raw.view_for(self.user)
        return view

    def words(self) -> str:
        return " ".join(self.rng.choice(WORDS) for _ in range(self.rng.randint(1, 5)))

    def vector(self, text: str):
        return self.emb.embed([text])[0]

    def add_node(self, node_id: str | None = None) -> str:
        r, i = self.rng, next(self.serial)
        node_id = node_id or f"{r.choice(['a', 'b', 'Z', 'é', '𝄞', ''])}n{i:03d}"
        kind = r.choice([NodeKind.MEMORY] * 4 + [NodeKind.CONCEPT, NodeKind.SKILL, NodeKind.TASK])
        label = f"{r.choice(PEOPLE)} @ 2025-0{r.randint(1, 9)}-11" if kind == NodeKind.MEMORY else self.words()
        node = Node(node_id, kind, label, self.words())
        self.store.add_node(node, None if r.random() < 0.12 else self.vector(node.text))
        return node_id

    def add_edge(self, a: str | None = None, b: str | None = None) -> None:
        r, ids = self.rng, self.store.node_ids()
        if not ids:
            return
        a, b = a or r.choice(ids), b or r.choice(ids + [a or ids[0]])  # self-loops happen
        weight = r.choice([1.0, 0.5, 0.25, 0.3, 0.7])
        self.store.add_edge(Edge(f"e{r.randrange(10**9):09d}", a, b, r.choice(["uses", "related", "next"]), weight))

    def fill(self, nodes: int = 60, edges: int = 110):
        for _ in range(nodes):
            self.add_node()
        for _ in range(edges):
            self.add_edge()
        return self

    def write(self) -> str:
        r, s = self.rng, self.store
        ids = s.node_ids()
        op = r.choice(["add", "edge", "close", "update", "vector", "rewrite", "reindex", "purge"]) if ids else "add"
        if op == "add":
            new = self.add_node()
            self.add_edge(new)
        elif op == "edge":
            self.add_edge()
        elif op == "close":
            edges = [e for i in ids for e in s.edges_of(i)]
            if edges:
                s.close_edge(r.choice(edges).id)
        elif op == "update":
            s.update_node(r.choice(ids), text=self.words())
        elif op == "vector":
            s.update_node(r.choice(ids), vector=self.vector(self.words()))
        elif op == "rewrite":
            text = self.words()
            s.rewrite_node(r.choice(ids), text=text, vector=self.vector(text))
        elif op == "reindex":
            s.reindex_node(r.choice(ids), self.vector(self.words()), self.words())
        else:
            s.purge_nodes(r.sample(ids, min(3, len(ids))))
        return op


def config(rng: random.Random) -> LimboConfig:
    return LimboConfig(
        seed_k=rng.choice([0, 1, 3, 8]),
        text_seed_k=rng.choice([0, 3, 8]),
        max_hops=rng.choice([0, 1, 2, 3]),
        expand_top=rng.choice([0, 2, 6]),
        expand_k=rng.choice([0, 1, 4]),
        w_text=rng.choice([0.0, 0.3]),
        backfill_k=rng.choice([0, 1, 7, 200]),
        seed_tokens=rng.choice([0, 100]),
        graph_gate=rng.choice([0.0, 0.5]),
        speaker_bonus=rng.choice([0.0, 0.2]),
        speaker_penalty=rng.choice([0.0, 0.1]),
        decompose=rng.random() < 0.3,
        use_graph=rng.random() < 0.9,
        use_expand=rng.random() < 0.9,
        use_text=rng.random() < 0.9,
    )


def task(rng: random.Random, store) -> ShortTermMemory:
    ids = store.node_ids()
    refs = tuple(rng.sample(ids, min(2, len(ids)))) if rng.random() < 0.4 else ()
    stm = ShortTermMemory(CLOCK)
    steps = [Step(f"s{i}", " ".join(rng.sample(WORDS, 2))) for i in range(rng.choice([0, 0, 1, 3]))]
    stm.start(Task("t", rng.choice(QUERIES), refs=refs), steps)
    if steps and rng.random() < 0.7:
        stm.set_status("s0", StepStatus.DOING)
        stm.focus("s0")
    return stm


def both(monkeypatch, limbo: Limbo, stm, budget: int = 900):
    """Native and Python result of the same question on the same store; they must be equal."""
    failed, lib = L.native_fallbacks, native.lib
    ran = {"Scorer": 0, "backfill": 0}

    def counted(name):
        def call(*args):
            ran[name] += 1
            return getattr(lib, name)(*args)

        return call

    monkeypatch.setattr(native, "lib", SimpleNamespace(Scorer=counted("Scorer"), backfill=counted("backfill")))
    found = limbo.candidates(stm, budget)
    have = {e.node_id for e in found[::2]}
    filled = limbo._backfill(stm, have) if limbo.config.backfill_k else []
    report = limbo.preload(stm, budget)
    packed = (limbo.entries, limbo.render(), report.candidates, report.used_tokens)
    assert L.native_fallbacks == failed, "the compiled path gave up"
    assert ran["Scorer"] >= 2 and (not limbo.config.backfill_k or ran["backfill"] >= 2)
    monkeypatch.setattr(native, "lib", None)
    try:
        assert found == limbo.candidates(stm, budget)
        if limbo.config.backfill_k:
            assert filled == limbo._backfill(stm, have)
        report = limbo.preload(stm, budget)
        assert packed == (limbo.entries, limbo.render(), report.candidates, report.used_tokens)
    finally:
        monkeypatch.setattr(native, "lib", lib)
    return found, filled


@needs_native
@pytest.mark.parametrize("seed", list(range(24)))
def test_random_stores(tmp_path, monkeypatch, seed):
    rng = random.Random(seed)
    dim = rng.choice([3, 8, 15, 33, 64])
    world = Random(tmp_path / "m.db", seed, dim, user=rng.choice(["", "", "u2"]), keep=rng.random() < 0.7).fill()
    for _ in range(6):
        limbo = Limbo(world.store, world.emb, config=config(rng))
        with world.store.op(snapshot=rng.random() < 0.5):
            both(monkeypatch, limbo, task(rng, world.store))


@needs_native
def test_random_stores_really_exercise_the_scoring(tmp_path, monkeypatch):
    world = Random(tmp_path / "m.db", 5, 15).fill(120, 260)
    cfg = LimboConfig(backfill_k=50, speaker_bonus=0.2, speaker_penalty=0.1, text_seed_k=8)
    stm = ShortTermMemory(CLOCK)
    stm.start(Task("t", "What did Ada cook with the rover?", refs=tuple(world.store.node_ids()[:2])))
    found, _ = both(monkeypatch, Limbo(world.store, world.emb, config=cfg), stm, 3000)
    kinds = {r.split(":")[0] for e in found for r in e.reasons}
    assert kinds == {"ref", "knn", "text", "edge", "near"} and max(e.hops for e in found) >= 2
    assert len({e.score for e in found}) < len(found)  # ties, broken by id


@needs_native
@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("user", ["", "u2"])
def test_after_writes(tmp_path, monkeypatch, user, keep):
    """One Limbo and one store kept across writes: nothing stale, checked against a fresh view."""
    world = Random(tmp_path / "m.db", 11, 8, user=user, keep=keep).fill(40, 70)
    world.store.warm()
    cfg = LimboConfig(backfill_k=30, speaker_bonus=0.2, speaker_penalty=0.1, seed_k=4)
    limbo = Limbo(world.store, world.emb, config=cfg)
    seen = set()
    for _ in range(60):
        seen.add(world.write())
        stm = task(world.rng, world.store)
        found, filled = both(monkeypatch, limbo, stm)
        fresh = world.open()
        other = Limbo(fresh, world.emb, config=cfg)
        assert found == other.candidates(stm, 900)
        assert filled == other._backfill(stm, {e.node_id for e in found[::2]})
        fresh.close()
    assert len(seen) == 8


@needs_native
def test_inside_a_transaction_and_after_rollback(tmp_path, monkeypatch):
    world = Random(tmp_path / "m.db", 3, 8).fill(40, 70)
    limbo = Limbo(world.store, world.emb, config=LimboConfig(backfill_k=30))
    stm = task(random.Random(1), world.store)
    before, _ = both(monkeypatch, limbo, stm)

    class Undo(Exception):
        pass

    with pytest.raises(Undo):
        with world.store.tx():
            for _ in range(15):
                world.write()
                both(monkeypatch, limbo, stm)
            raise Undo
    after, _ = both(monkeypatch, limbo, stm)
    assert after == before


@needs_native
@pytest.mark.parametrize("keep", [True, False])
def test_two_connections_and_users(tmp_path, monkeypatch, keep):
    path = tmp_path / "m.db"
    one = Random(path, 21, 15, keep=keep).fill(30, 50)
    two = Random(path, 22, 15, keep=keep)
    two.serial = itertools.count(1000)
    other = Random(path, 23, 15, user="u2", keep=keep)
    for i in one.store.node_ids()[:12]:  # the same ids under another user
        other.add_node(i)
    for _ in range(20):
        other.add_edge()
    cfg = LimboConfig(backfill_k=20)
    mine = Limbo(one.store, one.emb, config=cfg)
    theirs = Limbo(other.store, other.emb, config=cfg)
    for turn in range(30):
        writer = [one, two, other][turn % 3]
        writer.write()
        stm = task(one.rng, one.store)
        found, _ = both(monkeypatch, mine, stm)  # sees what the other connection wrote
        assert found == Limbo(two.store, one.emb, config=cfg).candidates(stm, 900)
        both(monkeypatch, theirs, task(other.rng, other.store))


@needs_native
def test_nothing_keeps_the_matrix_after_a_load(tmp_path):
    world = Random(tmp_path / "m.db", 6, 8).fill(30, 40)
    limbo = Limbo(world.store, world.emb, config=LimboConfig(backfill_k=20))
    stm = task(random.Random(3), world.store)
    for free in (world.store.drop_caches, lambda: world.store.purge_nodes(world.store.node_ids()[:5])):
        limbo.preload(stm, 900)
        matrix = weakref.ref(world.store._matrix[1])
        free()
        gc.collect()
        assert matrix() is None


@needs_native
def test_failure_falls_back_to_python(tmp_path, monkeypatch):
    world = Random(tmp_path / "m.db", 4, 8).fill(30, 40)
    limbo = Limbo(world.store, world.emb, config=LimboConfig(backfill_k=20))
    stm = task(random.Random(2), world.store)
    found, filled = both(monkeypatch, limbo, stm)

    def broken(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(native, "lib", SimpleNamespace(Scorer=broken, backfill=broken))
    failed = L.native_fallbacks
    assert limbo.candidates(stm, 900) == found
    assert limbo._backfill(stm, {e.node_id for e in found[::2]}) == filled
    assert L.native_fallbacks == failed + 2


@needs_native
def test_scores_that_are_not_finite_are_refused(tmp_path):
    import array

    ids, ok = ["a", "b"], np.ones(2, np.uint8)
    bad = np.array([np.nan, 1.0], np.float32)
    with pytest.raises(ValueError):
        native.lib.backfill(ids, 0, [bad], ok, [], [], 2)
    assert native.lib.backfill(ids, 0, [array.array("f", [1.0, 1.0])], ok, ["b"], [], 2) == ["b", "a"]
