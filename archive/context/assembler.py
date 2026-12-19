"""Assemble STM + Limbo into the text the model receives (ARCHITECTURE §3)."""

from collections.abc import Sequence

from archive.contracts import ContextBudget, ContextPack, TokenCounter

STM_HEADER = "## Short-term memory (current task)"
LIMBO_HEADER = "## Limbo (preloaded long-term knowledge for this task)"
LIMBO_NOTE = "Long-term memory holds more; use the ltm_* tools to search it."


def _frame(stm_text: str, limbo_text: str) -> str:
    return f"{STM_HEADER}\n{stm_text}\n\n{LIMBO_HEADER}\n{LIMBO_NOTE}\n{limbo_text}"


def frame_tokens(stm_text: str, counter: TokenCounter) -> int:
    """Tokens of everything except the Limbo body: pass to compute_budget."""
    return counter.count(_frame(stm_text, ""))


def assemble(
    stm_text: str,
    limbo_text: str,
    limbo_ids: Sequence[str],
    budget: ContextBudget,
    counter: TokenCounter,
) -> ContextPack:
    text = _frame(stm_text, limbo_text)
    return ContextPack(
        text=text,
        stm_text=stm_text,
        limbo_text=limbo_text,
        budget=budget,
        limbo_ids=tuple(limbo_ids),
        tokens=counter.count(text),
    )
