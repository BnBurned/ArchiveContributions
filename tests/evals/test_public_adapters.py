from datetime import UTC, datetime
from pathlib import Path

import pytest

from evals.public import common, locomo, longmemeval
from evals.public.common import Stats, entity_terms, validate

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def fresh_counters(monkeypatch):
    monkeypatch.setattr(longmemeval, "SKIPPED", [])
    monkeypatch.setattr(longmemeval, "STATS", Stats())
    monkeypatch.setattr(locomo, "SKIPPED", {"adversarial": 0, "no_evidence": 0,
                                            "unknown_evidence_ids": 0})  # fmt: skip
    monkeypatch.setattr(locomo, "STATS", Stats())


def lme(split=None, limit=None):
    return list(longmemeval.load_worlds(split, limit, FIX / "longmemeval_tiny.json"))


def loc(split=None):
    return list(locomo.load_worlds(split, None, FIX / "locomo_tiny.json"))


def test_lme_gold_tags_and_skips():
    ws = lme()
    assert [w.meta["id"] for w in ws] == ["q1", "q2", "q5"]
    assert sorted(longmemeval.SKIPPED) == ["q3_abs", "q4"]
    q1 = ws[0].tasks[0]
    assert q1.gold == {"lme:q1:0:sA:0"} and q1.task.title == "What colour is my bike?"
    assert q1.task.instruction == "Question date: 2024/03/02 (Sat) 10:00"
    assert q1.gold_tags["lme:q1:0:sA:0"] == {"single-session-user"}
    q2 = ws[1].tasks[0]  # no has_answer: whole answer session, tagged session_level
    assert "session_level" in next(iter(q2.gold_tags.values()))
    assert q2.gold == {"lme:q2:1:sB:0", "lme:q2:1:sB:1", "lme:q2:2:sB:0", "lme:q2:2:sB:1"}


def test_lme_graph_and_episodes():
    w = lme()[0]
    nodes = {n.id: n for n in w.nodes}
    assert nodes["lme:q1:0:sA:0"].label == "user @ 2024-03-01"
    rel = {(e.src, e.relation, e.dst) for e in w.edges}
    assert ("lme:q1:0:sA:0", "next", "lme:q1:0:sA:1") in rel
    assert ("lme:q1:0:sA:0", "in session", "lme:q1:0:sA") in rel
    # zorvan is in 3 turns but in 2 of 2 sessions (> 30%): too common to be an entity
    assert [n for n in w.nodes if n.kind == "concept"] == []
    assert len(w.episodes) == 4
    assert w.episodes[0].occurred_at == datetime(2024, 3, 1, 9, 0, tzinfo=UTC)
    assert [e.occurred_at for e in w.episodes] == sorted(e.occurred_at for e in w.episodes)


def test_lme_dates_caps_splits():
    lme()
    assert longmemeval.STATS.bad_dates == 1
    assert longmemeval.STATS.capped == 1 and longmemeval.STATS.capped_gold == 1
    q5 = next(w for w in lme() if w.meta["id"] == "q5")
    parts = sorted((n for n in q5.nodes if n.kind == "memory"), key=lambda n: n.id)
    assert len(parts) > 1 and all(len(n.text) <= common.TEXT_CAP for n in parts)  # v5: split
    assert parts[0].label.endswith(f"(part 1/{len(parts)})")
    assert q5.tasks[0].gold == {n.id for n in parts}  # a split gold turn needs all parts
    # ADR-0015: 20% per question type; one or two questions per type round to 0
    assert [w.meta["id"] for w in lme("dev")] == []
    assert [w.meta["id"] for w in lme("test")] == ["q1", "q2", "q5"]
    assert lme(limit=1)[0].meta["id"] == "q1"
    with pytest.raises(ValueError):
        lme("nope")


def test_locomo():
    ws = loc()
    bad_dates = locomo.STATS.bad_dates
    w = ws[0]
    assert [t.task.title for t in w.tasks] == ["When did Ada join the choir?", "What did Ada show?",
                                               "Two pieces"]  # fmt: skip
    assert locomo.SKIPPED == {"adversarial": 1, "no_evidence": 1, "unknown_evidence_ids": 1}
    assert w.tasks[1].gold == {"loc:c1:D2:1"}  # stringified evidence list parsed
    assert w.tasks[2].gold == {"loc:c1:D1:2", "loc:c1:D2:2"}  # "a; b" split
    assert w.tasks[0].gold_tags["loc:c1:D1:1"] == {"cat2"}
    text = {n.id: n.text for n in w.nodes}
    assert text["loc:c1:D2:1"].endswith("[shares an image: a photo of a choir stage]")
    assert "rivenly" in entity_terms(text["loc:c1:D1:2"])
    assert [x.meta["id"] for x in loc("dev")] == ["c1", "c2"]
    assert [x.meta["id"] for x in loc("test")] == ["c3"]
    assert bad_dates == 1  # c2's 'garbage' date


def test_entity_terms_rules():
    assert entity_terms("Hello there. I met Ayla in Port Velin with 120 people in 2023.") == [
        "ayla", "port", "velin", "120", "2023"]  # fmt: skip
    assert entity_terms("The cat") == []


def test_entity_session_share_rule():
    sessions = [
        common.Session(f"s{k}", f"session {k}", datetime(2024, 1, k + 1, tzinfo=UTC),
                       [common.Turn(f"s{k}:0", "user", "I met Velmora at noon." if k < 2 else
                                    "Nothing here.")])
        for k in range(10)
    ]  # fmt: skip
    from archive.contracts import Task
    from evals.bench.world import BenchTask

    task = BenchTask(Task("t", "q"), (), frozenset({"s0:0"}), {}, {}, "en")
    w = common.build_world("longmemeval", 0, sessions, [task], {"id": "x"}, Stats())
    ents = [n for n in w.nodes if n.kind == "concept"]
    assert [n.label for n in ents] == ["velmora"]  # 2 turns, 2 of 10 sessions
    assert {(e.src, e.relation) for e in w.edges if e.dst == ents[0].id} == {
        ("s0:0", "mentions"), ("s1:0", "mentions")}  # fmt: skip


def test_validate_catches_errors():
    w = lme()[0]
    from dataclasses import replace

    with pytest.raises(ValueError, match="missing endpoint"):
        validate(replace(w, edges=(*w.edges, replace(w.edges[0], id="x", dst="ghost"))))
    with pytest.raises(ValueError, match="duplicate node"):
        validate(replace(w, nodes=(*w.nodes, w.nodes[0])))


def test_deterministic():
    assert lme() == lme() and loc() == loc()


def test_lme_dev_split_is_stratified_and_deterministic():
    data = [
        {"question_id": f"{t}{i}", "question_type": t}
        for t in ("a", "b", "c")
        for i in range({"a": 10, "b": 20, "c": 5}[t])
    ]
    dev = longmemeval.dev_ids(data)
    assert dev == longmemeval.dev_ids(list(reversed(data)))  # order-independent
    by_type = {t: sum(1 for i in dev if i.startswith(t)) for t in "abc"}
    assert by_type == {"a": 2, "b": 4, "c": 1}
    items = list(enumerate(data))
    dev_ids = {q["question_id"] for _, q in longmemeval._split(items, "dev")}
    test_ids = {q["question_id"] for _, q in longmemeval._split(items, "test")}
    assert dev_ids == dev and not dev_ids & test_ids and len(dev_ids | test_ids) == len(data)


def test_split_text_and_legacy_truncation():
    text = "A" * 1000 + ". " + "B" * 1000 + ".\n\n" + "C" * 400
    parts = common.split_text(text)
    assert all(len(p) <= common.TEXT_CAP for p in parts) and len(parts) == 2
    squash = str.maketrans("", "", " \n")
    assert "".join(parts).translate(squash) == text.translate(squash)  # nothing lost
    assert common.split_text("short") == ["short"]
    assert common.split_text("x" * 3200) == ["x" * 1500, "x" * 1500, "x" * 200]
