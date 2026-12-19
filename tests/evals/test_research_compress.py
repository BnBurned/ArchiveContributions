"""T-123: sentence splitting, scoring, cap and renderer for compression."""

from __future__ import annotations

import numpy as np
import pytest

from archive.contracts import Node, NodeKind
from archive.embed import HashingEmbedder
from evals.conditions.research.compress import (
    CompressRender,
    SentenceScorer,
    cap_count,
    compress_text,
    split_sentences,
)


class _Echo:
    """Tiny deterministic embedder: vector = bag of normalised char codes.

    Uses HashingEmbedder under the hood for realistic normalised vectors.
    """

    def __init__(self) -> None:
        self._h = HashingEmbedder(dim=64)
        self.embedder_id = "echo:64"
        self.dim = 64

    def embed(self, texts):
        return self._h.embed(list(texts))


# ─── splitting ───
def test_split_sentences_basic():
    assert split_sentences("A. B! C? D") == ["A.", "B!", "C?", "D"]


def test_split_sentences_newline():
    assert split_sentences("one\ntwo\n\nthree") == ["one", "two", "three"]


def test_split_sentences_preserves_order_and_punctuation():
    s = "I went home. Then I ate! Was it good? Yes."
    out = split_sentences(s)
    assert out == ["I went home.", "Then I ate!", "Was it good?", "Yes."]
    # Order in output must match original positions
    positions = [s.index(x) for x in out]
    assert positions == sorted(positions)


def test_split_sentences_drops_blank():
    assert split_sentences("   \n  ") == []


def test_split_sentences_single_no_terminal():
    assert split_sentences("a single fragment") == ["a single fragment"]


# ─── cap ───
def test_cap_sentences_fixed():
    assert cap_count("sentences", 2, 10) == 2
    assert cap_count("sentences", 4, 3) == 3  # cannot exceed available


def test_cap_fraction_ceil():
    assert cap_count("fraction", 0.3, 10) == 3
    assert cap_count("fraction", 0.5, 5) == 3  # ceil(2.5)
    assert cap_count("fraction", 0.3, 1) == 1  # at least 1


def test_cap_fraction_at_least_one():
    assert cap_count("fraction", 0.1, 4) == 1


def test_cap_unknown_mode():
    with pytest.raises(ValueError):
        cap_count("bogus", 1, 4)


# ─── scoring ───
def test_scorer_ranks_matching_sentence_higher():
    e = _Echo()
    q = "pottery class"
    sents = ["the weather was nice today", "I signed up for a pottery class"]
    sc = SentenceScorer(e, q).scores(sents)
    assert sc[1] > sc[0]


def test_scorer_empty_query_zero():
    e = _Echo()
    sc = SentenceScorer(e, "").scores(["a", "b"])
    assert np.allclose(sc, 0.0)


def test_scorer_empty_sentences_zero():
    e = _Echo()
    assert len(SentenceScorer(e, "x").scores([])) == 0


# ─── compress_text ───
def test_short_node_unchanged():
    e = _Echo()
    t = "A. B. C."
    assert compress_text(t, "x", e, cap_mode="sentences", cap_value=1, min_chars=300) == t


def test_cap_two_keeps_two_in_original_order():
    e = _Echo()
    t = "Unrelated filler one. Another filler here. Pottery class details follow. More filler."
    out = compress_text(t, "pottery class", e, cap_mode="sentences", cap_value=2, min_chars=0)
    kept = split_sentences(out)
    assert len(kept) == 2
    # Original order preserved
    idx = [t.index(k) for k in kept]
    assert idx == sorted(idx)
    assert "Pottery class details follow." in kept


def test_fraction_cap_count():
    e = _Echo()
    t = ". ".join(f"Sentence number {i}" for i in range(10)) + "."
    out = compress_text(t, "sentence", e, cap_mode="fraction", cap_value=0.3, min_chars=0)
    assert len(split_sentences(out)) == 3


def test_keeps_substring_answer():
    e = _Echo()
    answer = "blue ceramic mug"
    t = (
        "We talked about many things yesterday. "
        f"She gave me a {answer} for my birthday. "
        "The rain continued all afternoon."
    )
    out = compress_text(t, "what did she give", e, cap_mode="sentences", cap_value=1, min_chars=0)
    assert answer in out  # guard: answer string survives compression


def test_no_compression_when_cap_covers():
    e = _Echo()
    t = "One. Two."
    assert compress_text(t, "x", e, cap_mode="sentences", cap_value=5, min_chars=0) == t


# ─── renderer ───
def _node(text: str) -> Node:
    return Node("n1", NodeKind.MEMORY, "User @ 2023-01-01", text, "en")


def test_render_keeps_header_and_compresses_body():
    e = _Echo()
    text = (
        "Filler sentence about nothing important. The secret answer is forty two. More filler text."
    )
    r = CompressRender(
        e, cap_mode="sentences", cap_value=1, min_chars=0, query_text="secret answer"
    )
    block = r(_node(text))
    assert block.startswith("[memory] User @ 2023-01-01 (id=n1)\n  ")
    assert "secret answer" in block


def test_render_short_node_passes_through():
    e = _Echo()
    r = CompressRender(e, cap_mode="sentences", cap_value=1, min_chars=600, query_text="x")
    block = r(_node("tiny"))
    assert block == "[memory] User @ 2023-01-01 (id=n1)\n  tiny"


def test_render_with_ref_and_relations():
    e = _Echo()
    r = CompressRender(e, cap_mode="sentences", cap_value=1, min_chars=600, query_text="x")
    block = r(_node("body"), relations=[("out", "next", "other node")], ref="#3")
    assert block.splitlines()[0] == "[memory] User @ 2023-01-01 (#3)"
    assert "relations: next → other node" in block


def test_render_empty_text_no_body_line():
    e = _Echo()
    r = CompressRender(e, cap_mode="sentences", cap_value=1, min_chars=600, query_text="x")
    block = r(_node(""))
    assert block == "[memory] User @ 2023-01-01 (id=n1)"


def test_render_caches_per_node():
    e = _Echo()
    calls = []
    orig = e.embed

    def spy(texts):
        calls.append(len(list(texts)))
        return orig(texts)

    e.embed = spy
    text = "A long enough sentence about pottery. Another sentence here."
    r = CompressRender(e, cap_mode="sentences", cap_value=1, min_chars=0, query_text="pottery")
    r(_node(text))
    n = len(calls)
    r(_node(text))  # second render (relations pass) must reuse cache
    assert len(calls) == n
