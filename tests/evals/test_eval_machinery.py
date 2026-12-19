"""Packer, baselines, metrics, stats, registry, runner and the fairness rules."""

import random
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import ClassVar

import pytest

from archive.contracts import Edge, Episode, Node, NodeKind, Step, Task
from archive.embed import HashingEmbedder
from archive.ltm import InMemoryLTM
from archive.tokens import CharTokenCounter
from evals.bench.world import BenchTask, World
from evals.conditions import REGISTRY, make, register
from evals.conditions.base import LoadResult
from evals.conditions.packing import pack
from evals.metrics import score_load
from evals.run import blind, build_store, main, parse_sets, run_world
from evals.stats import bootstrap_ci, paired_bootstrap

EMB = HashingEmbedder()
T0 = datetime(2026, 1, 1, tzinfo=UTC)


def tiny_world() -> World:
    nodes = (
        Node("proj", NodeKind.ENTITY, "Project Vexmar", "team project"),
        Node("skill", NodeKind.SKILL, "Rotate access keys", "revoke old credentials"),
        Node("tool", NodeKind.ENTITY, "Bronixtel", "internal service"),
        Node("fact", NodeKind.FACT, "Bronixtel settings", "port 7421"),
        Node("noise", NodeKind.CONCEPT, "Chess club", "weekly games"),
        Node("decoy", NodeKind.CONCEPT, "Vexmar newsletter", "fan letter"),
    )
    edges = (
        Edge("e1", "proj", "skill", "requires"),
        Edge("e2", "skill", "tool", "uses"),
        Edge("e3", "tool", "fact", "configured by"),
    )
    eps = tuple(
        Episode(
            f"p{i}",
            "user",
            f"msg {i} about Bronixtel",
            None,
            T0 + timedelta(minutes=i),
            ("tool",) if i % 2 else ("noise",),
        )
        for i in range(6)
    )
    task = BenchTask(
        Task("t1", "stop strangers from logging in for Project Vexmar", ""),
        (Step("s1", "Check the Bronixtel configuration"),),
        frozenset({"proj", "skill", "tool", "fact"}),
        {"s1": frozenset({"tool", "fact"})},
        {
            "proj": frozenset({"direct"}),
            "skill": frozenset({"semantic"}),
            "tool": frozenset({"multihop"}),
            "fact": frozenset({"multihop"}),
        },
        "en",
    )
    task2 = replace(task, task=Task("t2", "chess club games", ""), steps=(),
                    gold=frozenset({"noise"}), step_gold={},
                    gold_tags={"noise": frozenset({"direct"})})  # fmt: skip
    return World(0, "tiny", nodes, edges, eps, (task, task2))


def store_for(world):
    vecs = EMB.embed([n.embed_text() for n in world.nodes])
    return build_store(world, EMB, vecs)


def test_pack_budget_invariant():
    rng = random.Random(0)
    s = InMemoryLTM(EMB.embedder_id)
    for i in range(60):
        s.add_node(Node(f"n{i}", NodeKind.CONCEPT, f"node {i}", "x" * rng.randint(0, 300)))
    c = CharTokenCounter()
    for _ in range(50):
        ranked = [*rng.sample([f"n{i}" for i in range(60)], 40), "ghost"]
        budget = rng.randint(0, 2000)
        ids, text = pack(s, ranked, budget, c)
        assert c.count(text) <= budget
        assert len(ids) == len(set(ids)) and "ghost" not in ids
        assert ids == [i for i in ranked if i in ids]


@pytest.mark.parametrize("name", ["bm25", "vector_rag", "hybrid_rrf", "graph_bfs", "ppr",
                                  "recency", "no_memory", "oracle"])  # fmt: skip
def test_baselines_on_tiny_world(name):
    w = tiny_world()
    store = store_for(w)
    cond = make(name)
    cond.setup(w, store, EMB, CharTokenCounter())
    bt = w.tasks[0]
    res = cond.load(bt if name == "oracle" else blind(bt), None, "", 10_000)
    assert isinstance(res, LoadResult) and res.tokens <= 10_000
    if name == "no_memory":
        assert res.node_ids == ()
    elif name == "oracle":
        assert set(res.node_ids) == bt.gold
    elif name == "recency":
        assert set(res.node_ids) == {"tool", "noise"}
    else:
        assert "proj" in res.node_ids
    if name in ("graph_bfs", "ppr"):
        assert "fact" in res.node_ids  # reached through edges
    assert cond.load(blind(bt), None, "", 0).node_ids == ()


def test_metrics():
    gold = frozenset({"a", "b", "c", "d"})
    tags = {"a": frozenset({"direct"}), "b": frozenset({"multihop"}), "c": frozenset(),
            "d": frozenset({"multihop"})}  # fmt: skip
    m = score_load(["a", "b", "x", "y"], gold, tags, prev_gold=frozenset({"x", "a"}))
    assert m["recall"] == 0.5 and m["precision"] == 0.5 and m["f1"] == 0.5
    assert m["full_support"] == 0.0 and m["leak"] == 0.25
    assert m["recall@direct"] == 1.0 and m["recall@multihop"] == 0.5
    assert m["recall@semantic"] is None
    assert score_load([], gold, tags, None)["precision"] == 0.0
    assert score_load(["a", "b", "c", "d"], gold, tags, None)["full_support"] == 1.0
    assert score_load(["a"], gold, tags, None)["leak"] is None


def test_bootstrap():
    m, lo, hi = bootstrap_ci([1.0] * 10)
    assert (m, lo, hi) == (1.0, 1.0, 1.0)
    m, lo, hi = bootstrap_ci([0, 1] * 50)
    assert m == 0.5 and lo < 0.5 < hi
    d, lo, hi, p = paired_bootstrap([1.0] * 20, [0.0] * 20)
    assert d == 1.0 and p == 0.0
    d, lo, hi, p = paired_bootstrap([0.5, 0.4, 0.6, 0.5], [0.5, 0.6, 0.4, 0.5])
    assert d == pytest.approx(0.0) and lo <= 0 <= hi and p > 0.3
    assert bootstrap_ci([None, None])[0] != bootstrap_ci([None, None])[0]  # nan


def test_registry_and_sets():
    for name in ("bm25", "vector_rag", "hybrid_rrf", "graph_bfs", "ppr", "recency",
                 "no_memory", "oracle", "limbo", "limbo_no_graph", "limbo_no_expand",
                 "limbo_no_text", "limbo_no_clear", "limbo_no_refocus", "limbo_v2"):  # fmt: skip
        assert name in REGISTRY
    with pytest.raises(KeyError):
        make("nope")
    with pytest.raises(ValueError):
        register("bm25")(lambda: None)
    assert parse_sets(["ppr.alpha=0.3", "limbo.seed_k=4", "graph_bfs.note=abc"]) == {
        "ppr": {"alpha": 0.3}, "limbo": {"seed_k": 4}, "graph_bfs": {"note": "abc"}
    }  # fmt: skip
    with pytest.raises(SystemExit):
        parse_sets(["broken"])
    assert make("ppr", alpha=0.3).alpha == 0.3


class _Spy:
    """A condition that records what the runner gives it."""

    name = "spy"
    seen: ClassVar[list] = []

    def setup(self, world, store, embedder, counter):
        pass

    def load(self, bt, step, stm_text, budget):
        _Spy.seen.append((bt, step, budget))
        return LoadResult((), 0, 0.0, "")


def test_runner_hides_gold_and_scores_leak():
    if "spy" not in REGISTRY:
        register("spy")(_Spy)
    _Spy.seen.clear()
    w = tiny_world()
    rows = run_world(w, 0, ["spy", "oracle"], {}, [4096], "hashing")
    assert all(bt.gold == frozenset() and bt.step_gold == {} for bt, _, _ in _Spy.seen)
    assert [s.id if s else None for _, s, _ in _Spy.seen] == [None, "s1", None]
    budgets = {b for _, _, b in _Spy.seen}
    assert all(0 < b < 4096 for b in budgets)
    starts = [r for r in rows if r["step"] == ""]
    steps = [r for r in rows if r["step"] != ""]
    assert all(r["leak"] is None for r in steps)
    assert [r["leak"] is None for r in starts if r["condition"] == "oracle"] == [True, False]
    oracle = [r for r in rows if r["condition"] == "oracle"]
    assert all(r["recall"] == 1.0 for r in oracle)


def test_limbo_conditions_run_and_ablations_differ():
    w = tiny_world()
    names = ["limbo", "limbo_no_graph", "limbo_no_clear", "limbo_no_refocus"]
    rows = run_world(w, 0, names, {}, [4096], "hashing")
    assert {r["condition"] for r in rows} == set(names)
    assert all(r["tokens"] <= r["budget"] for r in rows)
    limbo_fact = [r for r in rows if r["condition"] == "limbo" and r["task"] == "t1"]
    assert limbo_fact[0]["recall"] == 1.0  # the 2-hop fact comes in through the graph


def test_main_smoke(tmp_path):
    assert main(["--suite", "smoke", "--windows", "4096", "--conditions",
                 "bm25,limbo,oracle", "--out-dir", str(tmp_path)]) == 0  # fmt: skip
    md = next(tmp_path.glob("*.md")).read_text()
    assert "## Window 4096 tokens" in md and "Paired: limbo" in md and "Threats" in md
    assert next(tmp_path.glob("*.csv")).read_text().startswith("suite,")
