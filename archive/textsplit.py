"""Splitting of long turns into parts (shared by the library and the evaluation harness)."""

from __future__ import annotations

import re

TEXT_CAP = 1500
# v5 (ADR-0016): turns longer than TEXT_CAP are split into consecutive parts instead
# of being truncated (29% of LongMemEval turns are longer; answers deep in long
# assistant replies were lost). False reproduces the graphs behind v1-v4 numbers.
SPLIT_LONG_TURNS = True
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_text(text: str, cap: int = TEXT_CAP) -> list[str]:
    """Parts of at most `cap` characters, cut at paragraph, then sentence, then hard."""
    if len(text) <= cap:
        return [text]
    pieces: list[str] = []
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        units = [para] if len(para) <= cap else _SENTENCE_END.split(para)
        for u in units:
            while len(u) > cap:  # one sentence longer than the cap
                pieces.append(u[:cap])
                u = u[cap:]
            if u:
                pieces.append(u)
    parts: list[str] = []
    for piece in pieces:
        sep = "\n\n" if parts and "\n\n" in text else " "
        if parts and len(parts[-1]) + len(sep) + len(piece) <= cap:
            parts[-1] = parts[-1] + sep + piece
        else:
            parts.append(piece)
    return parts
