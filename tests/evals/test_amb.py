"""AMB adapter (T-109): document parsing, graph building, and the provider.

The provider tests need AMB's `memory_bench` package and skip without it; the
graph tests run everywhere.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from archive.contracts import NodeKind
from evals.amb.graph import build_unit, turns_of
from evals.public.common import TEXT_CAP


@dataclass
class Doc:
    id: str
    content: str
    timestamp: str | None = None
    user_id: str | None = None


LOCOMO = [
    {"speaker": "Maria", "dia_id": "D1:1", "text": "I had dinner with my mom in Ankara."},
    {"speaker": "John", "dia_id": "D1:2", "text": "Nice!", "blip_caption": "a photo of soup"},
    {"speaker": "John", "dia_id": "D1:3", "text": ""},
]
LME = [{"role": "user", "content": "My dog Biscuit likes İstanbul."}, {"role": "assistant"}]


def test_turns_of_locomo_longmemeval_and_plain_text():
    assert turns_of(json.dumps(LOCOMO)) == [
        ("Maria", "I had dinner with my mom in Ankara."),
        ("John", "Nice! [shares an image: a photo of soup]"),
    ]
    assert turns_of(json.dumps(LME)) == [("user", "My dog Biscuit likes İstanbul.")]
    long = "para one\n\n" + "x" * (TEXT_CAP + 10)
    chunks = turns_of(long)
    assert [len(t) for _, t in chunks] == [8, TEXT_CAP, 10]
    assert turns_of("") == [] and turns_of("[]") == []


def test_build_unit_maps_turns_to_documents_and_dates():
    docs = [
        Doc("conv_session_1", json.dumps(LOCOMO), "2023-05-04T13:56:00+00:00"),
        Doc("conv_session_2", json.dumps(LME), None),
    ]
    g = build_unit("conv", docs)
    turns = {n.id: n for n in g.world.nodes if n.kind == NodeKind.MEMORY}
    assert sorted(g.doc_of) == sorted(turns)
    assert {g.doc_of[n] for n in turns} == {"conv_session_1", "conv_session_2"}
    first = turns["amb:conv:S0:T0"]
    assert first.label == "Maria @ 2023-05-04" and "Ankara" in first.text
    assert g.when_of["amb:conv:S0:T0"].year == 2023
    assert g.when_of["amb:conv:S1:T0"].year == 2023  # no timestamp: dated fallback
    rels = {e.relation for e in g.world.edges}
    assert {"in session", "next"} <= rels


def test_provider_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("memory_bench")
    monkeypatch.setenv("ARCHIVE_AMB_EMBEDDER", "hashing")
    monkeypatch.setenv("ARCHIVE_AMB_WINDOW", "4096")
    from memory_bench.models import Document

    from evals.amb.provider import ArchiveMemoryProvider

    p = ArchiveMemoryProvider()
    p.prepare(tmp_path)
    p.ingest([
        Document("u1_s1", json.dumps(LOCOMO), user_id="u1", timestamp="2023-05-04T13:56:00"),
        Document("u2_s1", json.dumps(LME), user_id="u2", timestamp="2023-06-01T10:00:00"),
    ])  # fmt: skip
    docs, raw = p.retrieve("Who did Maria have dinner with?", user_id="u1")
    assert raw is None  # AMB would send a raw response to the model instead of the context
    assert len(docs) == 1 and "dinner with my mom" in docs[0].content
    assert docs[0].source_ids == ["u1_s1"] and "Biscuit" not in docs[0].content  # units isolated
    ranked, _ = p.retrieve("Biscuit dog", k=1, user_id="u2")
    assert [d.id for d in ranked] == ["u2_s1"] and ranked[0].content.startswith("user @ 2023-06-01")
    assert p.retrieve("anything", user_id="nobody")[0] == []
    log = [json.loads(x) for x in (Path(tmp_path) / "archive" / "retrieve-log.jsonl").open()]
    assert log[0]["used_tokens"] <= log[0]["budget_tokens"] and log[0]["window"] == 4096
    p.cleanup()
