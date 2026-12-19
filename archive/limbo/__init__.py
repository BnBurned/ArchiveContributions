"""Limbo: task-scoped swap memory. Cleared on task change, preloaded from the
long-term graph (embedding neighbourhood + spreading activation), packed
into the token budget derived from the model context window."""

from archive.limbo.limbo import Limbo

__all__ = ["Limbo"]
