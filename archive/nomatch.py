"""no_match: tell the reader that the memory may not hold what the question asks (vB4.3).

Evidence is the best cosine between the question and any stored message (the vectors exactly as the
store holds them) and, against false alarms, whether a name of the question (a capitalised word that
is not the first) occurs in a few stored messages. A question whose best cosine is under the
embedder's threshold and that has no such name hit is flagged. The threshold belongs to the embedder (`THRESHOLDS`); an embedder
without one is refused when the switch is turned on, never guessed.

What this does and does not detect: a question about something the memory does not talk about
(another conversation, another topic) is caught almost always. A misleading question that swaps the
person ("What did Ada say about X?" when Can said it) is not: the topic is in the memory. The note
therefore only says the memory MAY not contain the answer. It never says the answer is "no".

No language model; no import of the file modules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from archive.casefold import fold, tokens
from archive.contracts import NodeKind
from archive.embed import embed_queries
from archive.limbo.qexpand import STOP

MODES = ("off", "flag", "empty")

# Lowest best-cosine per (embedder, context_index) at which a question is not flagged. The values belong
# to the vectors as the store holds them, so the index text counts too.
THRESHOLDS: dict[tuple[str, str], float] = {
    ("potion", "off"): 0.400,
    ("potion", "prev"): 0.387,
    ("potion", "vB2"): 0.395,  # base="vB2": its own index text
    ("gemma", "off"): 0.488,
    ("gemma", "prev"): 0.495,
    ("potion-2m", "off"): 0.508,
    ("potion-2m", "prev"): 0.484,
    ("potion-8m", "off"): 0.420,
    ("potion-8m", "prev"): 0.422,
    ("hashing", "off"): 0.242,  # separates weakly: a catch rate of 40 % at 5 % false flags
    ("hashing", "prev"): 0.222,
}

MIN_MESSAGES = 20  # fewer stored messages than this: the score says too little, nothing is flagged
NAME_DF = 3  # a capitalised word of the question (not the first) found in 1..NAME_DF stored messages: a name hit
NAME_MIN_LEN = 3
# Only names prevent a flag: other rare words are shared between unrelated conversations too often.


class NoMatchError(ValueError):
    """Raised for settings that cannot work (no threshold for the embedder)."""


@dataclass(frozen=True)
class Evidence:
    top: float  # best cosine between the question and any stored message (0.0 if none)
    messages: int  # stored messages looked at
    rare: tuple[str, ...]  # names of the question found in a few stored messages (a name hit)


@dataclass(frozen=True)
class Match:
    """Result of the last recall, `mem.last_match()`."""

    score: float | None
    threshold: float | None
    decision: str  # "match" | "no_match" | "unknown"
    reason: str
    mode: str = "off"

    def as_dict(self) -> dict:
        return {"score": self.score, "threshold": self.threshold, "decision": self.decision,
                "reason": self.reason, "mode": self.mode}


def threshold_for(embedder: str, context_index: str = "off") -> float:
    t = THRESHOLDS.get((embedder, context_index))
    if t is None:
        known = ", ".join(sorted({f"{e}/{c}" for e, c in THRESHOLDS})) or "none yet"
        raise NoMatchError(
            f"no_match has no measured threshold for embedder={embedder!r} with context_index="
            f"{context_index!r} (measured: {known}). Use one of those, or turn no_match off."
        )
    return t


def key_of(s: dict) -> tuple[str, str]:
    """The THRESHOLDS key of a settings dict: (embedder, context_index), or (embedder, "vB2") for base vB2
    (its own index text)."""
    return s["embedder"], "vB2" if s.get("base") == "vB2" else s["context_index"]


def check_settings(s: dict) -> None:
    """Called when settings are validated: raise for a mode that cannot work."""
    if s.get("no_match", "off") != "off":
        threshold_for(*key_of(s))


def features(store, embedder, question: str, qvec=None, count: int | None = None, *, cap: int = NAME_DF + 1) -> Evidence:
    """Evidence for one question against the memory messages of `store` (`count`: how many messages
    the question may see, when the store is narrowed to a period)."""
    n = _count(store) if count is None else count
    if n == 0:
        return Evidence(0.0, 0, ())
    if qvec is None:
        qvec = embed_queries(embedder, [question])[0]
    hits = store.knn(qvec, 1, kinds=[NodeKind.MEMORY])
    top = float(hits[0].score) if hits else 0.0
    rare = []
    seen = set()
    words = re.findall(r"\w+", question)
    for w in words[1:]:  # the first word is capitalised anyway
        if not w[0].isupper() or len(w) < NAME_MIN_LEN or w.isdigit():
            continue
        t = fold(w)
        if t in seen or t in STOP:
            continue
        seen.add(t)
        df = len(store.text_search(t, cap, kinds=[NodeKind.MEMORY]))
        if 1 <= df <= NAME_DF:
            rare.append(w)
    return Evidence(top, n, tuple(rare))


def _count(store) -> int:
    ids = store.node_ids([NodeKind.MEMORY])
    return len(ids)


def judge(limbo, question: str, s: dict, count: int | None = None) -> Match:
    """The no_match decision for `question` against the store `limbo` searches."""
    threshold = threshold_for(*key_of(s))
    memo = getattr(limbo, "_qmemo", None)  # the vector the search is about to use anyway
    qvec = memo[1][0] if memo is not None and memo[0] == (question,) else None
    return decide(features(limbo.store, limbo.embedder, question, qvec, count), threshold, s["no_match"])


def decide(ev: Evidence, threshold: float, mode: str) -> Match:
    if ev.messages == 0:
        return Match(None, threshold, "no_match", "the memory has no messages", mode)
    if ev.messages < MIN_MESSAGES:
        return Match(round(ev.top, 4), threshold, "unknown",
                     f"only {ev.messages} messages: too few to judge", mode)
    if ev.top >= threshold:
        return Match(round(ev.top, 4), threshold, "match", "a stored message is close to the question", mode)
    if ev.rare:
        return Match(round(ev.top, 4), threshold, "match",
                     f"no close message, but the memory contains the name {', '.join(ev.rare[:3])}", mode)
    return Match(round(ev.top, 4), threshold, "no_match",
                 "no stored message is close to the question and no name of the question occurs in the memory", mode)


def is_turkish(text: str) -> bool:
    low = text.lower()
    if any(c in low for c in "çğıöşü"):
        return True
    words = set(tokens(text))
    return bool(words & {"ne", "nedir", "kim", "nerede", "neden", "nasıl", "hangi", "kaç", "mi", "mı", "mu", "mü"})


def note(question: str) -> str:
    """One line placed before the memory text (or alone with mode "empty")."""
    if is_turkish(question):
        return ("Not: Bu hafızada sorunun cevabı olmayabilir (soruya yakın bir mesaj bulunamadı). "
                "Bu, cevabın \"hayır\" olduğu anlamına gelmez; yalnızca hafızada kayıt olmayabilir.")
    return ("Note: this memory may not contain the answer to this question (no stored message is close "
            "to it). That does not mean the answer is \"no\"; it only means nothing may have been recorded.")
