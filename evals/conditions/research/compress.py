"""T-123: query-focused extractive compression of loaded memories.

Limbo packs whole nodes into a token budget; long assistant replies waste most
of that budget on text irrelevant to the question. This condition swaps the
packer/renderer for the duration of a load so each packed node keeps only the
sentences most relevant to the query (cosine with the run's embedder), in
original order, up to a per-node cap. The header line is always kept. No word
lists, no content regex, no LLM.

Frozen grid (8 configs), fixed before the first run:
  cap_mode x cap_value: sentences {2, 4} or fraction of sentences {0.3, 0.5}
  min_chars in {300, 600}: only nodes longer than this are compressed
Scoring is embedding-only for the main grid; `_nobm25` variants are controls.

Guard metric (answer retention): measured by scripts/research/answer_retention.py.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import fields

import numpy as np

import archive.limbo.limbo as limbo_module
from archive.contracts import LimboConfig, Node
from evals.conditions import register
from evals.conditions.limbo import LimboCondition, frozen_config

# Matches the adapter's splitter (evals/public/common.py) for consistency, but
# operates per node text only; newlines count as boundaries too.
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    """Split node text into sentences, preserving original order.

    Boundaries: sentence-final . ! ? followed by whitespace, or a newline.
    No content-specific rules. Whitespace-only pieces are dropped.
    """
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def cap_count(mode: str, value: int | float, n_sentences: int) -> int:
    """Number of sentences to keep. 'sentences' -> fixed k; 'fraction' -> ceil(frac*n).

    Always at least 1 so a long node never loses its whole body.
    """
    if n_sentences <= 0:
        return 0
    if mode == "sentences":
        return min(int(value), n_sentences)
    if mode == "fraction":
        return max(1, math.ceil(float(value) * n_sentences))
    raise ValueError(f"unknown cap_mode {mode!r}")


class SentenceScorer:
    """Cosine score of each sentence against the query, under the run's embedder.

    Sentences are embedded in one batch per node. Deterministic.
    """

    def __init__(self, embedder, query_text: str) -> None:
        self.embedder = embedder
        self.query_text = query_text
        self._qv = embedder.embed([query_text])[0] if query_text else None

    def scores(self, sentences: Sequence[str]) -> np.ndarray:
        if self._qv is None or not sentences:
            return np.zeros(len(sentences), dtype=np.float64)
        vs = self.embedder.embed(list(sentences))  # (n, dim), L2-normalised
        return np.asarray(vs @ self._qv, dtype=np.float64)


def compress_text(
    text: str,
    query_text: str,
    embedder,
    *,
    cap_mode: str,
    cap_value: int | float,
    min_chars: int,
    scorer: SentenceScorer | None = None,
) -> str:
    """Return query-focused extractive compression of `text`.

    Nodes at or below `min_chars` stay whole. Otherwise sentences are scored by
    cosine to the query, the top `cap_count` are kept in original order, joined
    by a single space. Empty sentences / empty query degrade gracefully.
    """
    if len(text) <= min_chars:
        return text
    sentences = split_sentences(text)
    if len(sentences) <= 1:
        return text
    k = cap_count(cap_mode, cap_value, len(sentences))
    if k >= len(sentences):
        return text
    scorer = scorer or SentenceScorer(embedder, query_text)
    sc = scorer.scores(sentences)
    order = sorted(range(len(sentences)), key=lambda i: (-sc[i], i))[:k]
    return " ".join(sentences[i] for i in sorted(order))


class CompressRender:
    """Drop-in renderer matching archive.context.render.render_node's shape but
    compressing the node body. Header line always kept verbatim."""

    def __init__(self, embedder, *, cap_mode, cap_value, min_chars, query_text) -> None:
        self.embedder = embedder
        self.cap_mode = cap_mode
        self.cap_value = cap_value
        self.min_chars = min_chars
        self.query_text = query_text
        self.scorer = SentenceScorer(embedder, query_text)
        self._cache: dict[str, str] = {}  # node id -> compressed text (one load)

    def __call__(self, node: Node, relations: Sequence = (), ref: str | None = None) -> str:
        if node.text and len(node.text) > self.min_chars:
            if node.id not in self._cache:
                self._cache[node.id] = compress_text(
                    node.text,
                    self.query_text,
                    self.embedder,
                    cap_mode=self.cap_mode,
                    cap_value=self.cap_value,
                    min_chars=self.min_chars,
                    scorer=self.scorer,
                )
            text = self._cache[node.id]
        else:
            text = node.text
        lines = [f"[{node.kind}] {node.label} ({ref or f'id={node.id}'})"]
        if text:
            lines.append(f"  {text}")
        if relations:
            parts = [
                f"{rel} → {other}" if direction == "out" else f"← {rel} {other}"
                for direction, rel, other in relations
            ]
            lines.append("  relations: " + "; ".join(parts))
        return "\n".join(lines)


class CompressedLimbo(LimboCondition):
    """Limbo v4 with the renderer swapped for a query-focused compressing one."""

    def __init__(
        self, name: str, *, cap_mode: str, cap_value: int | float, min_chars: int, **config: object
    ) -> None:
        limbo_keys = {"clear", "refocus"} | {f.name for f in fields(LimboConfig)}
        cfg = {k: v for k, v in config.items() if k in limbo_keys}
        super().__init__(name, **cfg)
        self.cap_mode = cap_mode
        self.cap_value = cap_value
        self.min_chars = min_chars

    def setup(self, world, store, embedder, counter) -> None:
        super().setup(world, store, embedder, counter)
        self.embedder = embedder

    def load(self, bt, step, stm_text, budget):
        q = f"{bt.task.title}\n{bt.task.instruction}".strip()
        if step is not None:
            q += f" {step.text}"
        renderer = CompressRender(
            self.embedder,
            cap_mode=self.cap_mode,
            cap_value=self.cap_value,
            min_chars=self.min_chars,
            query_text=q,
        )
        original = limbo_module.render_node
        limbo_module.render_node = renderer
        try:
            return super().load(bt, step, stm_text, budget)
        finally:
            limbo_module.render_node = original


# ─── frozen grid: 8 configs on v4 ───
V4_CFG = {**frozen_config("limbo_v2_config"), "relations": "auto", "ids": "short"}

GRID: list[tuple[str, int | float, int]] = [
    ("sentences", 2, 300),
    ("sentences", 2, 600),
    ("sentences", 4, 300),
    ("sentences", 4, 600),
    ("fraction", 0.3, 300),
    ("fraction", 0.3, 600),
    ("fraction", 0.5, 300),
    ("fraction", 0.5, 600),
]


def cond_name(cap_mode: str, cap_value: int | float, min_chars: int) -> str:
    v = str(cap_value).replace(".", "")
    short = "s" if cap_mode == "sentences" else "f"
    return f"c_{short}{v}_m{min_chars}"


def _factory(nm, cm, cv, mc):
    def make(**kw):
        return CompressedLimbo(nm, cap_mode=cm, cap_value=cv, min_chars=mc, **{**V4_CFG, **kw})

    return make


for _cm, _cv, _mc in GRID:
    register(cond_name(_cm, _cv, _mc))(_factory(cond_name(_cm, _cv, _mc), _cm, _cv, _mc))
