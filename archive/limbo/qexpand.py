"""Query decomposition and pseudo-relevance feedback helpers for Limbo (phase 3 B).

No LLM, no network: regex clause splitting, capitalised entities, tf-idf term pick.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable

from archive.casefold import tokens

STOP = set(
    """a an the and or but if so of to in on at by for with about from as into over after before
    is are was were be been being am do does did done have has had having i me my we our you your
    he she it they them his her its their this that these those there here what when where which
    who whom whose why how can could would should will shall may might must not no yes than then
    also just very too more most some any all each both other such own same so up out off again
    s t don didn doesn isn wasn aren ve ll d re m like get got go going went one two""".split()
)
_SPLIT = re.compile(
    r"[,;?]|\b(?:and|or|but|while|whereas|before|after|when|where|which|who|that|because)\b",
    re.IGNORECASE,
)
_CAP = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{2,})\b")
MAX_SUB = 4


def content(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOP and len(t) > 1]


def entities(text: str) -> list[str]:
    """Capitalised words that do not start the question (names, places)."""
    seen: list[str] = []
    for m in _CAP.finditer(text):
        w = m.group(1)
        if w.lower() not in STOP and w not in seen:
            seen.append(w)
    return seen


def sub_queries(text: str) -> list[str]:
    """Clauses with at least two content words, then one query per entity (when the
    question names two or more), each entity with the question's other content words.
    Never the whole question itself; at most MAX_SUB."""
    q = " ".join(text.split())
    full = content(q)
    out: list[str] = []
    for part in _SPLIT.split(q):
        part = part.strip()
        if len(content(part)) >= 2 and content(part) != full and part not in out:
            out.append(part)
    ents = entities(q)
    if len(ents) >= 2:
        low = {e.lower() for e in ents}
        rest = [t for t in full if t not in low]
        for e in ents:
            s = " ".join([e, *rest])
            if s not in out:
                out.append(s)
    return out[:MAX_SUB]


def prf_terms(
    docs: Iterable[str], query: str, df: Callable[[str], tuple[int, int]] | None, n_terms: int
) -> list[str]:
    """Terms from the feedback docs not in the query, best by tf * idf (capitalised
    entities get a 1.5x bonus). Without `df`, longer words stand in for rarity."""
    qset = set(tokens(query))
    tf: Counter[str] = Counter()
    caps: set[str] = set()
    for d in docs:
        for t in set(content(d)):
            if t not in qset and not t.isdigit():
                tf[t] += 1
        caps.update(w.lower() for w in re.findall(r"\b[A-Z][a-z]{2,}\b", d))
    scored = []
    for t, c in tf.items():
        if df is None:
            idf = min(len(t), 10) / 5.0
        else:
            d, n = df(t)
            idf = math.log(1.0 + (n - d + 0.5) / (d + 0.5))
        scored.append((c * idf * (1.5 if t in caps else 1.0), t))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [t for _, t in scored[:n_terms]]
