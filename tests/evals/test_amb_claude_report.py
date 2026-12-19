"""AMB report filtering and the Claude Agent SDK LLM (SDK mocked, no network)."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass

import pytest

from evals.amb import report


def _run(ids_correct: dict[str, bool], conv: str = "conv-41") -> dict:
    return {
        "answer_llm": "claude:x",
        "judge_llm": "claude:y",
        "results": [
            {"query_id": q, "correct": c, "answer": "a", "meta": {"sample_id": conv}}
            for q, c in ids_correct.items()
        ],
    }


def test_summarize_filters_conversations_and_ids():
    d = _run({"a": True, "b": False, "c": True})
    d["results"][2]["meta"]["sample_id"] = "conv-26"
    s = report.summarize("x", d, {"conv-41"})
    assert s["n"] == 2 and set(s["rows"]) == {"a", "b"}
    s = report.summarize("x", d, None, {"c"})
    assert s["n"] == 1 and s["rows"] == {"c": 1.0}


def test_published_rows_restricted_to_first_run_questions(tmp_path):
    ours = tmp_path / "ours" / "rag" / "s.json"
    pub = tmp_path / "pub" / "rag" / "s.json"
    for p, d in ((ours, _run({"a": True, "b": False})), (pub, _run({"a": True, "z": True}))):
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps(d), encoding="utf-8")
    out = tmp_path / "r.md"
    report.main(["--runs", str(ours), "--published", str(pub), "--title", "T", "--out", str(out)])
    text = out.read_text(encoding="utf-8")
    assert "# AMB test run: T" in text
    assert "| pub (published) | claude:x / claude:y | 1 |" in text


@dataclass
class _Result:
    is_error: bool = False
    subtype: str = "success"
    api_error_status: int | None = None
    errors: list | None = None
    structured_output: object = None
    result: str | None = None
    duration_ms: int = 5
    total_cost_usd: float = 0.0
    usage: dict | None = None
    num_turns: int = 1


def _fake_sdk(monkeypatch, replies: list, seen: list):
    mod = types.ModuleType("claude_agent_sdk")

    class ClaudeAgentOptions:
        def __init__(self, **kw):
            self.kw = kw

    async def query(prompt, options):
        seen.append((prompt, options.kw))
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        yield r

    mod.ClaudeAgentOptions, mod.ResultMessage, mod.query = ClaudeAgentOptions, _Result, query
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", mod)


def test_claude_llm_isolated_structured_query(monkeypatch, tmp_path):
    pytest.importorskip("memory_bench")
    from memory_bench.llm.base import Schema

    from evals.amb import claude_llm

    seen: list = []
    _fake_sdk(monkeypatch, [_Result(structured_output={"answer": "x"})], seen)
    monkeypatch.setenv("OMB_CLAUDE_LOG", str(tmp_path / "log.jsonl"))
    monkeypatch.setenv("OMB_CLAUDE_STRUCTURED", "1")
    llm = claude_llm.ClaudeAgentLLM("claude-opus-5-5")
    out = llm.generate("q", Schema(properties={"answer": {"type": "string"}}, required=["answer"]))
    assert out == {"answer": "x"}
    kw = seen[0][1]
    assert kw["model"] == "claude-opus-5-5" and kw["tools"] == [] and kw["setting_sources"] == []
    assert kw["output_format"]["schema"]["required"] == ["answer"]
    assert llm.model_id == "claude:claude-opus-5-5@medium"
    assert json.loads((tmp_path / "log.jsonl").read_text())["model"] == "claude-opus-5-5"


def test_claude_llm_retries_then_parses_text(monkeypatch):
    pytest.importorskip("memory_bench")
    from memory_bench.llm.base import Schema

    from evals.amb import claude_llm

    monkeypatch.setattr(claude_llm, "_RETRY_BASE_DELAY", 0.0)
    seen: list = []
    replies = [RuntimeError("overloaded"), _Result(is_error=True), _Result(result='{"a": "1"}')]
    _fake_sdk(monkeypatch, replies, seen)
    out = claude_llm.ClaudeAgentLLM("m").generate("q", Schema(properties={}, required=["a"]))
    assert out == {"a": "1"} and len(seen) == 3


def test_limit_wait_and_reply_parsing():
    pytest.importorskip("memory_bench")
    import datetime as dt

    from evals.amb import claude_llm

    now = dt.datetime(2026, 11, 25, 7, 40, tzinfo=dt.UTC)
    msg = "You've hit your 5-hour limit · resets 8:40am (UTC)"
    assert claude_llm.limit_wait_s(msg, now) == 3660.0
    assert claude_llm.limit_wait_s("hit your limit · resets 1am (UTC)", now) == 6 * 3600.0
    assert claude_llm.limit_wait_s("overloaded", now) is None
    assert claude_llm.parse_reply('```json\n{"a": 1}\n```') == {"a": 1}
    assert claude_llm.parse_reply('Sure: {"a": 2} done') == {"a": 2}


def test_one_turn_mode_puts_schema_in_prompt(monkeypatch):
    pytest.importorskip("memory_bench")
    from memory_bench.llm.base import Schema

    from evals.amb import claude_llm

    seen: list = []
    _fake_sdk(monkeypatch, [_Result(result='{"answer": "y"}')], seen)
    monkeypatch.delenv("OMB_CLAUDE_STRUCTURED", raising=False)
    s = Schema(properties={"answer": {"type": "string"}}, required=["answer"])
    assert claude_llm.ClaudeAgentLLM("m").generate("q", s) == {"answer": "y"}
    prompt, kw = seen[0]
    assert "keys answer" in prompt and kw["max_turns"] == 1 and "output_format" not in kw
    assert kw["env"] == {"DISABLE_PROMPT_CACHING": "1"}


def test_lenient_generate_caches_replies(monkeypatch, tmp_path):
    pytest.importorskip("memory_bench")
    from memory_bench.llm.base import Schema

    from evals.amb import run

    calls = []

    class _Msg:
        content = '{"answer": "x"}'

    class _Choice:
        message, finish_reason = _Msg(), "stop"

    class _Client:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    calls.append(kw)
                    return types.SimpleNamespace(choices=[_Choice()])

    monkeypatch.setenv("OMB_REPLY_CACHE", str(tmp_path / "cache.sqlite"))
    monkeypatch.setenv("OMB_RPM", "100000")
    monkeypatch.setattr(run, "_CACHE", [])
    s = Schema(properties={"answer": {"type": "string"}}, required=["answer"])
    assert run.lenient_generate(_Client, "m", "q", s) == {"answer": "x"}
    assert run.lenient_generate(_Client, "m", "q", s) == {"answer": "x"}
    assert len(calls) == 1  # second call replayed from disk
    monkeypatch.setenv("OMB_REASONING_EFFORT", "m=low")
    run.lenient_generate(_Client, "m", "q", s)
    assert len(calls) == 2 and calls[1]["extra_body"] == {"reasoning_effort": "low"}
