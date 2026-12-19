"""TaskWorld generator: determinism and every gold property (evals/README §3.1)."""

import pytest

from archive.casefold import tokens
from evals.bench.generator import SUITE_SEEDS, generate
from evals.bench.world import TAG_CROSSLINGUAL, TAG_MULTIHOP, TAG_SEMANTIC


def words(t):
    return {w for w in tokens(t) if len(w) >= 4}


def hops(world, src):
    adj = {}
    for e in world.edges:
        adj.setdefault(e.src, set()).add(e.dst)
        adj.setdefault(e.dst, set()).add(e.src)
    dist, frontier = {src: 0}, [src]
    while frontier:
        nxt = []
        for u in frontier:
            for v in adj.get(u, ()):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    nxt.append(v)
        frontier = nxt
    return dist


def test_deterministic():
    assert generate(3, "dev") == generate(3, "dev")
    assert generate(3, "dev") != generate(4, "dev")


def test_suite_seeds_disjoint():
    assert not set(SUITE_SEEDS["dev"]) & set(SUITE_SEEDS["test"])


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_gold_properties(seed):
    w = generate(seed, "dev")
    nodes = {n.id: n for n in w.nodes}
    edge_ids = {e.id for e in w.edges}
    assert len(nodes) == len(w.nodes) and len(edge_ids) == len(w.edges)
    assert all(e.src in nodes and e.dst in nodes for e in w.edges)
    assert [e.occurred_at for e in w.episodes] == sorted(e.occurred_at for e in w.episodes)
    overlaps = 0
    for i, bt in enumerate(w.tasks):
        text = f"{bt.task.title} {bt.task.instruction}"
        tw = words(text)
        direct = [g for g in bt.gold if "direct" in bt.gold_tags[g]]
        assert direct and 4 <= len(bt.gold) <= 12
        assert any(TAG_MULTIHOP in bt.gold_tags[g] for g in bt.gold)
        assert any(TAG_SEMANTIC in bt.gold_tags[g] for g in bt.gold)
        dist = hops(w, direct[0])
        for g in bt.gold:
            n = nodes[g]
            nw = words(f"{n.label} {n.text}")
            if TAG_MULTIHOP in bt.gold_tags[g]:
                assert min(hops(w, d).get(g, 99) for d in direct) >= 2 and dist[g] >= 2
                assert not nw & tw
            if TAG_SEMANTIC in bt.gold_tags[g]:
                assert len(nw & tw) <= 1
            if TAG_CROSSLINGUAL in bt.gold_tags[g]:
                assert n.lang != bt.lang
        # distractors: non-gold nodes sharing a label token with a gold label
        gold_label_words = set().union(*(words(nodes[g].label) for g in bt.gold))
        decoys = [n for n in w.nodes if n.id not in bt.gold and words(n.label) & gold_label_words]
        assert len(decoys) >= 3
        assert 2 <= len(bt.steps) <= 4
        for s in bt.steps:
            assert bt.step_gold[s.id]
            assert len(bt.step_gold[s.id] - bt.gold) <= 2
        if i and bt.gold & w.tasks[i - 1].gold:
            overlaps += 1
    assert 3 <= overlaps <= 20  # about 1 in 3 consecutive pairs share gold


def test_sizes():
    smoke, dev = generate(0, "smoke"), generate(0, "dev")
    assert 250 <= len(smoke.nodes) <= 400 and len(smoke.tasks) == 6
    assert 2800 <= len(dev.nodes) <= 3300 and len(dev.tasks) == 30
    with pytest.raises(ValueError):
        generate(0, "nope")
