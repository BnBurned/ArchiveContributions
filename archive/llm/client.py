"""Chat clients: an OpenAI-compatible HTTP client (stdlib only) and a scripted
fake for tests. A response is an assistant message dict:
{"role": "assistant", "content": str | None, "tool_calls": [...]?}."""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Iterable
from typing import Any, Protocol

from archive.errors import ConfigError

Message = dict[str, Any]


class ChatLLM(Protocol):
    def chat(self, messages: list[Message], tools: list[dict] | None = None) -> Message: ...


class OpenAICompatLLM:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 120.0) -> None:
        if not base_url or not model:
            raise ConfigError("base_url and model are required")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def chat(self, messages: list[Message], tools: list[dict] | None = None) -> Message:
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]


class ScriptedLLM:
    """Returns queued responses in order and records every call."""

    def __init__(self, responses: Iterable[Message]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[list[Message], list[dict] | None]] = []

    def chat(self, messages: list[Message], tools: list[dict] | None = None) -> Message:
        self.calls.append(([dict(m) for m in messages], tools))
        if not self.responses:
            raise RuntimeError("ScriptedLLM ran out of responses")
        return self.responses.pop(0)


def from_env() -> OpenAICompatLLM | None:
    base = os.environ.get("ARCHIVE_LLM_BASE_URL")
    model = os.environ.get("ARCHIVE_LLM_MODEL")
    if not base or not model:
        return None
    return OpenAICompatLLM(base, os.environ.get("ARCHIVE_LLM_API_KEY", ""), model)
