"""Limbo's token budget, derived from the active model's context window.

    available       = window - output_reserve - system_tokens - tool_tokens
    stm_tokens      = tokens(rendered STM)            (always loaded in full)
    dialogue        = ceil(available * dialogue_share) (room for live turns)
    limbo_tokens    = max(0, available - stm_tokens - dialogue)

A bigger window therefore loads more relevant long-term knowledge into
Limbo; a small one loads only the highest-scoring nodes. If STM alone does
not fit `available`, BudgetExceeded is raised: the task is too large for the
model and must be split, not silently truncated.
"""

import math

from archive.contracts import ContextBudget, ModelProfile
from archive.errors import BudgetExceeded

PROFILES: dict[str, ModelProfile] = {
    "tiny-4k": ModelProfile("tiny-4k", 4_096),
    "small-8k": ModelProfile("small-8k", 8_192),
    "mid-32k": ModelProfile("mid-32k", 32_768, output_reserve=4_096),
    "large-128k": ModelProfile("large-128k", 131_072, output_reserve=8_192),
}


def compute_budget(profile: ModelProfile, stm_tokens: int) -> ContextBudget:
    if stm_tokens < 0:
        raise ValueError("stm_tokens must be >= 0")
    if not 0.0 <= profile.dialogue_share < 1.0:
        raise ValueError("dialogue_share must be in [0, 1)")
    reserved = profile.output_reserve + profile.system_tokens + profile.tool_tokens
    available = profile.context_window - reserved
    if available <= 0 or stm_tokens > available:
        raise BudgetExceeded(
            f"{profile.name}: STM needs {stm_tokens} tokens, {max(available, 0)} available"
        )
    dialogue = math.ceil(available * profile.dialogue_share)
    limbo = max(0, available - stm_tokens - dialogue)
    return ContextBudget(
        window=profile.context_window,
        available=available,
        stm_tokens=stm_tokens,
        dialogue_reserve=dialogue,
        limbo_tokens=limbo,
    )


def profile_for_window(context_window: int) -> ModelProfile:
    """A profile for an arbitrary window, with reserves scaled like PROFILES. The output reserve
    ramps between the steps, so a larger window never leaves less room."""
    if context_window <= 65_536:
        output = max(1_024, min(4_096, 1_024 + context_window - 16_384))
    else:
        output = min(8_192, 4_096 + context_window - 65_536)
    return ModelProfile(f"window-{context_window}", context_window, output_reserve=output)
