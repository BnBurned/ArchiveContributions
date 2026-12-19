"""One agent turn: context (STM + Limbo) in the system prompt, LTM tools
available, every message logged to long-term memory as an episode."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from archive.llm.client import ChatLLM, Message

if TYPE_CHECKING:
    from archive.core import MemorySystem

DEFAULT_SYSTEM = (
    "You are an assistant with a three-tier memory. The short-term memory below is the "
    "current task. Limbo holds long-term knowledge preloaded for this task. If something "
    "you need is missing, search long-term memory with the ltm_* tools; pin what you "
    "will keep needing with limbo_pin."
)


def run_turn(
    ms: MemorySystem,
    llm: ChatLLM,
    user_message: str,
    *,
    system: str = DEFAULT_SYSTEM,
    max_tool_rounds: int = 4,
) -> str:
    ms.log("user", user_message)
    pack = ms.context()
    messages: list[Message] = [
        {"role": "system", "content": f"{system}\n\n{pack.text}"},
        {"role": "user", "content": user_message},
    ]
    for _ in range(max_tool_rounds + 1):
        reply = llm.chat(messages, ms.tools.specs)
        calls = reply.get("tool_calls") or []
        if not calls:
            content = reply.get("content") or ""
            ms.log("assistant", content)
            return content
        messages.append({"role": "assistant", "content": reply.get("content"), "tool_calls": calls})
        for call in calls:
            fn = call.get("function", {})
            result = ms.tools.call(fn.get("name", ""), fn.get("arguments") or "{}")
            ms.log("tool", f"{fn.get('name')}({json.dumps(fn.get('arguments'))}) -> {result}")
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
    content = "error: tool-call limit reached"
    ms.log("assistant", content)
    return content
