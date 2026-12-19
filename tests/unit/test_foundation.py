import numpy as np
import pytest

from archive.casefold import fold, tokens
from archive.context.budget import PROFILES, compute_budget, profile_for_window
from archive.context.render import node_relations, render_node
from archive.contracts import Edge, Embedder, ModelProfile, Node, NodeKind, TokenCounter
from archive.embed import HashingEmbedder, get_embedder
from archive.errors import BudgetExceeded, ConfigError
from archive.ltm import InMemoryLTM
from archive.tokens import CharTokenCounter


@pytest.mark.parametrize(
    ("a", "b"), [("İSTANBUL", "istanbul"), ("IŞIK", "ışık"), ("Iğdır", "ığdır")]
)
def test_fold_turkish_i(a, b):
    assert fold(a) == fold(b)


def test_tokens_folded():
    assert tokens("İstanbul'da IŞIK!") == ["istanbul", "da", "işik"]


def test_char_counter():
    c = CharTokenCounter(4)
    assert isinstance(c, TokenCounter)
    assert c.count("") == 0
    assert c.count("abcd") == 1
    assert c.count("abcde") == 2
    with pytest.raises(ValueError):
        CharTokenCounter(0)


def test_budget_scales_with_window():
    budgets = [compute_budget(PROFILES[n], 500).limbo_tokens for n in PROFILES]
    assert budgets == sorted(budgets)
    assert budgets[0] > 0


def test_budget_formula():
    p = ModelProfile("t", 10_000, output_reserve=1_000, system_tokens=500, tool_tokens=500)
    b = compute_budget(p, 1_000)
    assert b.available == 8_000
    assert b.dialogue_reserve == 2_000
    assert b.limbo_tokens == 5_000


def test_budget_stm_too_big():
    with pytest.raises(BudgetExceeded):
        compute_budget(PROFILES["tiny-4k"], 10_000)


def test_budget_never_negative():
    p = PROFILES["tiny-4k"]
    avail = compute_budget(p, 0).available
    assert compute_budget(p, avail).limbo_tokens == 0


def test_profile_for_window():
    assert profile_for_window(4096).context_window == 4096
    assert profile_for_window(200_000).output_reserve == 8_192


def test_hashing_embedder():
    e = HashingEmbedder(dim=64)
    assert isinstance(e, Embedder)
    v = e.embed(["İstanbul trafik", "istanbul trafik", "kedi"])
    assert v.shape == (3, 64)
    assert v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert v[0] @ v[1] > 0.99
    assert v[0] @ v[2] < v[0] @ v[1]
    assert np.array_equal(e.embed(["kedi"]), HashingEmbedder(dim=64).embed(["kedi"]))


def test_get_embedder():
    assert get_embedder("hashing").embedder_id == "hashing@v1:256"
    with pytest.raises(ConfigError):
        get_embedder("nope")


def test_render_node_deterministic(clock):
    s = InMemoryLTM("x", clock)
    s.add_node(Node("a", NodeKind.SKILL, "Run tests", "pytest -q"))
    s.add_node(Node("b", NodeKind.ENTITY, "pytest"))
    s.add_node(Node("c", NodeKind.ENTITY, "Release"))
    s.add_edge(Edge("e1", "a", "b", "uses"))
    s.add_edge(Edge("e2", "c", "a", "needs", weight=0.5))
    rels = node_relations(s, "a")
    assert rels == [("out", "uses", "pytest"), ("in", "needs", "Release")]
    assert node_relations(s, "a", prefer={"c"})[0] == ("in", "needs", "Release")
    text = render_node(s.get_node("a"), rels)
    assert text == (
        "[skill] Run tests (id=a)\n  pytest -q\n  relations: uses → pytest; ← needs Release"
    )
    assert render_node(s.get_node("b")) == "[entity] pytest (id=b)"
