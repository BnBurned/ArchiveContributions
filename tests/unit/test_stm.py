import json

import pytest

from archive.contracts import Step, StepStatus, Task
from archive.errors import DuplicateId, NoActiveTask, NotFound
from archive.stm import ShortTermMemory


@pytest.fixture
def stm(clock):
    s = ShortTermMemory(clock=clock)
    s.start(
        Task("t1", "Fix CI", "tests fail on main"), [Step("a", "Reproduce"), Step("b", "Patch")]
    )
    return s


def test_start_replaces_and_returns_previous(stm, clock):
    stm.focus("a")
    stm.add_reasoning("r1")
    stm.add_note("n1")
    prev = stm.start(Task("t2", "Poster"))
    assert prev.id == "t1" and stm.task.id == "t2"
    assert stm.steps == [] and stm.reasoning == [] and stm.notes == [] and stm.focused() is None
    assert stm.task.created_at is not None
    assert ShortTermMemory(clock).start(Task("x", "x")) is None
    with pytest.raises(DuplicateId):
        stm.start(Task("t3", "x"), [Step("a", "1"), Step("a", "2")])


def test_steps_add_move_status(stm):
    c = stm.add_step("Verify")
    assert c.id == "s3" and [s.id for s in stm.steps] == ["a", "b", "s3"]
    stm.add_step("First", step_id="z", position=0)
    assert stm.steps[0].id == "z"
    with pytest.raises(DuplicateId):
        stm.add_step("again", step_id="z")
    stm.move_step("z", 99)
    assert stm.steps[-1].id == "z"
    stm.set_status("a", StepStatus.DONE)
    assert [s.id for s in stm.open_steps()] == ["b", "s3", "z"]
    with pytest.raises(NotFound):
        stm.set_status("nope", StepStatus.DONE)
    with pytest.raises(NotFound):
        stm.move_step("nope", 0)
    stm.steps[0].text = "mutated copy"
    assert stm.steps[0].text == "Reproduce"


def test_focus_marks_doing(stm):
    s = stm.focus("b")
    assert s.status == StepStatus.DOING and stm.focused().id == "b"
    stm.set_status("a", StepStatus.DONE)
    assert stm.focus("a").status == StepStatus.DONE
    assert stm.focus(None) is None and stm.focused() is None
    with pytest.raises(NotFound):
        stm.focus("nope")


def test_no_task_errors(clock):
    s = ShortTermMemory(clock)
    for call in (lambda: s.add_step("x"), lambda: s.add_reasoning("x"), lambda: s.add_note("x"),
                 s.render):  # fmt: skip
        with pytest.raises(NoActiveTask):
            call()


def test_render_golden(stm):
    stm.set_status("a", StepStatus.DONE)
    stm.focus("b")
    for i in range(3):
        stm.add_reasoning(f"r{i}")
    stm.add_note("CI uses py3.12")
    assert stm.render(max_reasoning=2) == (
        "Task: Fix CI (id=t1)\n"
        "Instruction: tests fail on main\n"
        "Plan:\n"
        "  1. [done] Reproduce (id=a)\n"
        "  2. [doing] Patch (id=b) <- focus\n"
        "Reasoning (last 2 of 3):\n"
        "  - r1\n"
        "  - r2\n"
        "Notes:\n"
        "  - CI uses py3.12"
    )
    assert stm.render().count("  - r") == 3 and "Reasoning:" in stm.render()


def test_render_minimal_and_snapshot(clock):
    s = ShortTermMemory(clock)
    s.start(Task("t", "Only title"))
    assert s.render() == "Task: Only title (id=t)"
    snap = s.snapshot()
    json.dumps(snap)
    assert snap["task"]["id"] == "t" and snap["steps"] == [] and snap["focus"] is None
