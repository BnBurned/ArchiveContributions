"""Optional reasoning-model client. Archive works without it; it exists so the
model can actually consume the ContextPack and call the LTM tools.

Enabled by ARCHIVE_LLM_BASE_URL (OpenAI-compatible, e.g. .../v1),
ARCHIVE_LLM_API_KEY and ARCHIVE_LLM_MODEL. Tests use ScriptedLLM.
"""

from archive.llm.client import ChatLLM, OpenAICompatLLM, ScriptedLLM, from_env
from archive.llm.loop import DEFAULT_SYSTEM, run_turn

__all__ = ["DEFAULT_SYSTEM", "ChatLLM", "OpenAICompatLLM", "ScriptedLLM", "from_env", "run_turn"]
