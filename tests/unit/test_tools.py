import json

import pytest

from archive.context.tools import TOOL_SPECS, LTMTools, rrf
from archive.contracts import AccessReason, Edge, Episode, Node, NodeKind, ScoredId, Step, Task
from archive.embed import HashingEmbedder
from archive.limbo import Limbo
from archive.ltm import InMemoryLTM
from archive.stm import ShortTermMemory

EMB = HashingEmbedder(64)


@pytest.fixture
def setup(clock):
    s = InMemoryLTM(EMB.embedder_id, clock)
    for nid, label, text in [
        ("a", "zebrafish", "aquarium lab animal"),
        ("b", "zebrafish husbandry", "feeding schedule"),
        ("c", "Kalibrasyon", "lidar ofseti"),
    ]:
        n = Node(nid, NodeKind.CONCEPT, label, text)
        s.add_node(n, EMB.embed([n.embed_text()])[0])
    s.add_edge(Edge("e1", "a", "b", "has"))
    s.add_episode(Episode("p1", "user", "the zebrafish tank leaked", task_id="t1"))
    s.add_episode(Episode("p2", "user", "lunch", task_id="t2"))
    stm = ShortTermMemory(clock)
    stm.start(Task("t1", "zebrafish lab"), [Step("s1", "feed")])
    limbo = Limbo(s, EMB)
    limbo.preload(stm, 0)
    return s, LTMTools(s, EMB, limbo=limbo, task_id=lambda: "t1"), limbo


def test_specs():
    names = [t["function"]["name"] for t in TOOL_SPECS]
    assert names == ["ltm_search", "ltm_node", "ltm_history", "ltm_episodes", "limbo_pin"]
    for t in TOOL_SPECS:
        assert t["type"] == "function" and t["function"]["parameters"]["type"] == "object"
    no_limbo = LTMTools(InMemoryLTM(EMB.embedder_id), EMB)
    assert "limbo_pin" not in [t["function"]["name"] for t in no_limbo.specs]
    assert no_limbo.call("limbo_pin", {"node_id": "a"}).startswith("error")


def test_rrf_fuses_both_lists():
    fused = rrf([ScoredId("vec_only", 0.9), ScoredId("both", 0.8)],
                [ScoredId("both", 3.0), ScoredId("txt_only", 2.0)])  # fmt: skip
    assert [h.id for h in fused] == ["both", "vec_only", "txt_only"]


def test_search_logs_and_renders(setup):
    s, tools, _ = setup
    out = tools.call("ltm_search", json.dumps({"query": "zebrafish", "k": 2}))
    assert "(id=a)" in out and "(id=b)" in out
    assert s.access_history("a")[-1].reason == AccessReason.SEARCH
    assert s.access_history("a")[-1].task_id == "t1"
    assert tools.call("ltm_search", {"query": "   "}) == "no results"
    assert tools.call("ltm_search", {"query": "kalibrasyon", "kinds": ["concept"]}).count("(id=c)")


def test_node_history_episodes(setup):
    s, tools, _ = setup
    out = tools.call("ltm_node", {"node_id": "a"})
    assert "relations: has → zebrafish husbandry" in out and "versions: 1" in out
    s.update_node("a", text="moved to tank 2")
    hist = tools.call("ltm_history", {"node_id": "a"})
    assert "v1" in hist and "v2" in hist and "read" in hist
    assert tools.call("ltm_node", {"node_id": "zz"}) == "not found: zz"
    assert tools.call("ltm_history", {"node_id": "zz"}) == "not found: zz"
    assert "tank leaked" in tools.call("ltm_episodes", {"query": "zebrafish"})
    assert "lunch" in tools.call("ltm_episodes", {"task_id": "t2"})
    assert tools.call("ltm_episodes", {"query": "nothing-at-all"}) == "no episodes"


def test_pin(setup):
    _, tools, limbo = setup
    assert tools.call("limbo_pin", {"node_id": "c"}).startswith("ok: c pinned")
    assert limbo.pinned == ("c",)
    assert tools.call("limbo_pin", {"node_id": "ghost"}).startswith("error: NotFound")


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("nope", {}),
        ("ltm_search", "{not json"),
        ("ltm_search", "[1, 2]"),
        ("ltm_search", {"wrong": 1}),
        ("ltm_search", {"query": "x", "kinds": ["planet"]}),
    ],
)
def test_bad_input_never_raises(setup, name, args):
    _, tools, _ = setup
    assert tools.call(name, args).startswith("error")


def test_tools_accept_short_limbo_ids(setup):
    s, tools, limbo = setup
    limbo.preload(limbo._last_stm, 10_000)  # room to load: aliases #1.. exist
    first = limbo.node_ids[0]
    label = s.get_node(first).label
    assert tools.call("ltm_node", {"node_id": "#1"}).startswith(f"[concept] {label}")
    assert tools.call("ltm_history", {"node_id": "#1"}).startswith(f"history of {first}")
    assert tools.call("ltm_node", {"node_id": "#99"}) == "not found: #99"
