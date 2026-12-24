"""EmbeddingGemma embedder (ADR-0017). Needs the model (~1.2 GB) on first run."""

import numpy as np
import pytest

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def gemma():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    from archive.embed import get_embedder

    return get_embedder("gemma")


def test_shape_norm_and_id(gemma):
    v = gemma.embed(["kedi", "a cat"])
    assert v.shape == (2, 768) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert gemma.embedder_id.startswith("embeddinggemma-300m@")


def test_query_and_memory_prompts_differ(gemma):
    assert not np.allclose(gemma.embed(["rover"]), gemma.embed_query(["rover"]))


def test_turkish_english_paraphrase(gemma):
    q = gemma.embed_query(["Yarın İstanbul'a uçuyorum."])[0]
    d = gemma.embed(["I am flying to Istanbul tomorrow.", "The soup needs more salt."])
    assert q @ d[0] > q @ d[1] + 0.2


def test_batching_does_not_change_vectors(gemma):
    texts = ["short", "a much longer sentence about the rover wheel calibration " * 5]
    both = gemma.embed(texts)
    assert np.allclose(both[1], gemma.embed(texts[1:])[0], atol=1e-4)
