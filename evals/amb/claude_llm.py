"""AMB LLM backed by the Claude Agent SDK (`claude-agent-sdk`).

The SDK drives the Claude Code CLI, which authenticates the way the CLI does:
your `claude login` (Claude subscription) or `ANTHROPIC_API_KEY`. No key is
read here. Select it per role in evals/amb/run.py:

    OMB_ANSWER_LLM=claude OMB_ANSWER_MODEL=claude-opus-5-5

Each `generate` call is one isolated single-turn query: no built-in tools, no
filesystem settings, no CLAUDE.md (empty temp cwd), a short system prompt
instead of Claude Code's, and the JSON schema enforced through the SDK's
one-turn reply parsed as JSON (the SDK's structured output costs a second turn,
and the CLI's 1-hour prompt cache write costs 2x input on one-shot prompts, so
both are off by default). When the subscription's usage limit is hit, the call
sleeps until the reset time the CLI reports and continues. Settings:

| Variable | Default | Meaning |
|---|---|---|
| `OMB_CLAUDE_EFFORT` | `medium` | effort level (Claude Opus 5.5's API default) |
| `OMB_CLAUDE_STRUCTURED` | `0` | `1`: enforce the schema with the SDK's structured output |
| `OMB_CLAUDE_CACHE` | `0` | `1`: keep the CLI's prompt caching |
| `OMB_CLAUDE_LOG` | unset | append one JSON line per call (model, ms, cost, usage) |
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import re
import sys
import tempfile
import time

from memory_bench.llm.base import LLM, Schema

_SYSTEM = (
    "You answer questions about a user's past conversations using only the context "
    "in the prompt. Return the requested JSON object and nothing else."
)
_MAX_RETRIES = 6
_RETRY_BASE_DELAY = 10.0
_CWD = tempfile.mkdtemp(prefix="amb-claude-")
_LIMIT = re.compile(r"hit your .*limit.*resets (\d{1,2})(?::(\d{2}))?\s*(am|pm)", re.IGNORECASE)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def limit_wait_s(message: str, now: dt.datetime | None = None) -> float | None:
    """Seconds until the usage-limit reset named in a CLI error (UTC), else None."""
    m = _LIMIT.search(message)
    if not m:
        return None
    hour = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "pm" else 0)
    now = now or dt.datetime.now(dt.UTC)
    reset = now.replace(hour=hour, minute=int(m.group(2) or 0), second=0, microsecond=0)
    if reset <= now:
        reset += dt.timedelta(days=1)
    return min((reset - now).total_seconds() + 60.0, 6 * 3600.0)


def parse_reply(text: str) -> object:
    """JSON object from a reply that may wrap it in a code fence or prose."""
    text = _FENCE.sub("", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        return json.loads(text[start : end + 1]) if 0 <= start < end else None


def schema_instruction(schema: Schema) -> str:
    fields = json.dumps(schema.properties, ensure_ascii=False)
    keys = ", ".join(schema.required)
    return (
        f"\n\nReply with one JSON object only, no code fence, with the keys {keys}. "
        f"Field descriptions: {fields}"
    )


class ClaudeAgentLLM(LLM):
    def __init__(self, model: str | None = None) -> None:
        if not model:
            raise ValueError("claude: set OMB_ANSWER_MODEL / OMB_JUDGE_MODEL, e.g. claude-opus-5-5")
        self._model = model
        self._effort = os.environ.get("OMB_CLAUDE_EFFORT", "medium")
        self._log = os.environ.get("OMB_CLAUDE_LOG")
        self._structured = os.environ.get("OMB_CLAUDE_STRUCTURED", "0") == "1"
        self._cache = os.environ.get("OMB_CLAUDE_CACHE", "0") == "1"

    @property
    def model_id(self) -> str:
        return f"claude:{self._model}@{self._effort}"

    async def _query(self, prompt: str, schema: Schema) -> tuple[dict, dict]:
        from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

        kw: dict = {}
        if self._structured:
            kw["max_turns"] = 3  # structured output takes a tool turn
            kw["output_format"] = {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": schema.properties,
                    "required": schema.required,
                    "additionalProperties": False,
                },
            }
        else:
            kw["max_turns"] = 1
            prompt += schema_instruction(schema)
        options = ClaudeAgentOptions(
            model=self._model,
            system_prompt=_SYSTEM,
            tools=[],
            setting_sources=[],
            cwd=_CWD,
            effort=self._effort,
            env={} if self._cache else {"DISABLE_PROMPT_CACHING": "1"},
            **kw,
        )
        result = None
        async for msg in query(prompt=prompt, options=options):
            if isinstance(msg, ResultMessage):
                result = msg
        if result is None:
            raise RuntimeError("claude: no result message")
        if result.is_error:
            status = f"{result.subtype} {result.api_error_status} {result.errors}"
            raise RuntimeError(f"claude: {status}")
        data = result.structured_output
        if data is None and result.result:
            data = parse_reply(result.result)
        if not isinstance(data, dict) or any(k not in data for k in schema.required):
            raise ValueError(f"claude: reply does not match schema: {str(data)[:200]}")
        stats = {
            "ms": result.duration_ms,
            "cost_usd": result.total_cost_usd,
            "usage": result.usage,
            "turns": result.num_turns,
        }
        return data, stats

    def generate(self, prompt: str, schema: Schema) -> dict:
        delay = _RETRY_BASE_DELAY
        last: Exception | None = None
        attempt = 0
        while attempt < _MAX_RETRIES:
            try:
                data, stats = asyncio.run(self._query(prompt, schema))
                if self._log:
                    with open(self._log, "a", encoding="utf-8") as f:
                        row = {"model": self._model, "effort": self._effort, **stats}
                        f.write(json.dumps(row) + "\n")
                return data
            except Exception as e:  # CLI exits, rate limits, overload, malformed replies
                last = e
                wait = limit_wait_s(str(e))
                if wait is not None:  # subscription window used up: wait for the reset
                    print(f"claude: hit your usage limit, waiting {wait:.0f}s", file=sys.stderr)
                    time.sleep(wait)
                    continue
                attempt += 1
                if attempt < _MAX_RETRIES:
                    time.sleep(delay)
                    delay = min(delay * 2, 300.0)
        raise RuntimeError(f"claude: failed after {_MAX_RETRIES} attempts: {last}")
