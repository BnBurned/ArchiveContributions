"""MemorySystem end to end on the in-memory store (and SQLite when present)."""

import json

import pytest

pytest.importorskip("archive.limbo.limbo", reason="needs T-103 (Limbo)")

from archive.context.budget import PROFILES
from archive.contracts import AccessReason, NodeKind
from archive.core import MemorySystem
from archive.errors import NoActiveTask
from archive.llm import ScriptedLLM, run_turn


def _world(ms: MemorySystem) -> None:
    ms.remember("Orion rover", "school robotics rover project", NodeKind.ENTITY, node_id="orion")
    ms.remember(
        "Lidar calibration", "put rover on flat floor, run lidar_cal", NodeKind.SKILL, node_id="cal"
    )
    ms.remember("lidar_cal script", "needs ROS 2 Humble", NodeKind.ENTITY, node_id="script")
    ms.remember("ROS 2 Humble", "robot middleware release", NodeKind.ENTITY, node_id="ros")
    ms.remember("Science fair poster", "A1 poster due in May", NodeKind.ENTITY, node_id="poster")
    ms.remember(
        "Poster layout", "title band, three panels, QR code", NodeKind.SKILL, node_id="layout"
    )
    ms.relate("orion", "requires", "cal")
    ms.relate("cal", "uses", "script")
    ms.relate("script", "requires", "ros")
    ms.relate("poster", "follows", "layout")


@pytest.fixture(params=["memory", "sqlite"])
def ms(request, tmp_path, clock):
    path = None
    if request.param == "sqlite":
        pytest.importorskip("archive.ltm.sqlite_store")
        path = str(tmp_path / "brain.sqlite3")
    m = MemorySystem.open(path, "hashing", profile="small-8k", clock=clock, archive_tasks=False)
    _world(m)
    yield m
    m.close()


def test_requires_task(ms):
    with pytest.raises(NoActiveTask):
        ms.context()


def test_task_switch_clears_and_preloads(ms):
    ms.start_task(
        "Fix the Orion rover lidar drift",
        "lidar drifts at boot",
        steps=["Redo the calibration", "Check the ROS version"],
    )
    first = set(ms.limbo.node_ids)
    assert {"orion", "cal"} <= first
    pack = ms.context()
    assert pack.tokens <= PROFILES["small-8k"].context_window
    assert "## Short-term memory" in pack.text and "## Limbo" in pack.text
    assert "Fix the Orion rover lidar drift" in pack.text

    ms.start_task("Make the science fair poster", "poster layout for May")
    second = set(ms.limbo.node_ids)
    assert "poster" in second
    assert ms.stm.task.title == "Make the science fair poster"
    assert ms.limbo.task_id == ms.stm.task.id


def test_focus_refocuses(ms):
    ms.start_task("Fix the Orion rover lidar drift", steps=["Check the ROS 2 Humble version"])
    rep = ms.focus("s1")
    assert "ros" in ms.limbo.node_ids
    assert rep.task_id == ms.stm.task.id


def test_budget_follows_model_window(ms):
    ms.start_task("Fix the Orion rover lidar drift")
    small = ms.context().budget.limbo_tokens
    ms.set_profile("large-128k")
    big = ms.context().budget.limbo_tokens
    assert big > small
    ms.set_profile("tiny-4k")
    pack = ms.context()
    assert ms.limbo.used_tokens <= pack.budget.limbo_tokens


def test_access_log_and_versions(ms):
    ms.start_task("Fix the Orion rover lidar drift")
    hist = ms.store.access_history("orion")
    assert hist and hist[-1].reason == AccessReason.PRELOAD
    ms.revise("ros", text="robot middleware release, now Jazzy")
    assert [n.version for n in ms.store.node_history("ros")] == [1, 2]
    out = ms.tools.call("ltm_search", {"query": "poster"})
    assert "poster" in out.lower()
    assert ms.store.access_history("poster")[-1].reason == AccessReason.SEARCH


def test_episodes_logged_with_task(ms):
    ms.start_task("Fix the Orion rover lidar drift", task_id="t-lidar")
    ms.log("user", "lidar drifted again")
    assert [e.task_id for e in ms.store.episodes()] == ["t-lidar"]


def test_archive_tasks_keeps_history(tmp_path, clock):
    m = MemorySystem.open(None, "hashing", clock=clock, archive_tasks=True)
    _world(m)
    m.start_task("Fix the Orion rover lidar drift", task_id="t1")
    used = set(m.limbo.node_ids)
    m.start_task("Make the science fair poster", task_id="t2")
    task_node = m.store.get_node("t1")
    assert task_node is not None and task_node.kind == NodeKind.TASK
    assert {e.dst for e in m.store.edges_of("t1", "out")} == used


def test_run_turn_with_tool_call(ms):
    ms.start_task("Make the science fair poster")
    llm = ScriptedLLM(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "ltm_search",
                            "arguments": json.dumps({"query": "ROS"}),
                        },
                    }
                ],
            },
            {"role": "assistant", "content": "Use ROS 2 Humble."},
        ]
    )
    out = run_turn(ms, llm, "Which ROS release does the rover use?")
    assert out == "Use ROS 2 Humble."
    system = llm.calls[0][0][0]["content"]
    assert "## Limbo" in system
    assert any(t["function"]["name"] == "ltm_search" for t in llm.calls[0][1])
    tool_msg = llm.calls[1][0][-1]
    assert tool_msg["role"] == "tool" and "ROS" in tool_msg["content"]
    roles = [e.role for e in ms.store.episodes()]
    assert roles == ["user", "tool", "assistant"]
