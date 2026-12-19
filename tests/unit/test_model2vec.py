import numpy as np
import pytest

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def emb():
    pytest.importorskip("model2vec")
    from archive.embed.model2vec import Model2VecEmbedder

    try:
        return Model2VecEmbedder()
    except Exception as exc:  # offline or hub unavailable
        pytest.skip(f"model unavailable: {exc}")


def test_shape_norm_id(emb):
    v = emb.embed(["merhaba dünya", "hello world"])
    assert v.shape == (2, emb.dim) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert emb.embedder_id == f"model2vec@minishlab/potion-multilingual-128M:{emb.dim}"
    assert emb.embed([]).shape == (0, emb.dim)


def test_cross_lingual(emb):
    a, b, c = emb.embed(
        ["Ankara Türkiye'nin başkentidir", "The capital of Turkey is Ankara", "Kedi süt içer"]
    )
    assert a @ b > a @ c


def test_registry(emb):
    from archive.embed import get_embedder

    assert get_embedder("model2vec").embedder_id == emb.embedder_id
