"""Tests for archive.embed.weighted (T-121). Model tests are `slow` (download)."""

import numpy as np
import pytest

from archive.errors import ConfigError


def test_bad_weighting():
    with pytest.raises(ConfigError, match="weighting"):
        from archive.embed.weighted import WeightedModel2VecEmbedder

        WeightedModel2VecEmbedder(weighting="tfidf")


def test_bad_option():
    with pytest.raises(ConfigError, match="unknown weighted-embedder option"):
        from archive.embed.weighted import embedder_from_name

        embedder_from_name("sif:beta=2")


def test_corpus_stats_from_data():
    """Token counts and doc frequencies come from the reference corpus, not from any word list."""
    from archive.embed.weighted import WeightedModel2VecEmbedder

    class _Enc:
        def __init__(self, ids):
            self.ids = ids

    class _Tok:
        def encode_batch(self, texts, add_special_tokens=False):
            # deterministic fake tokenizer: each text is whitespace-split ints
            return [_Enc([int(t) for t in text.split()]) for text in texts]

    class _Model:
        embedding = np.zeros((10, 16), dtype=np.float32)
        tokenizer = _Tok()

    token_counts, doc_counts, n_docs = WeightedModel2VecEmbedder._corpus_stats(
        _Model(), ["2 3", "2 4"]
    )
    assert n_docs == 2
    assert token_counts[2] == 2  # in both docs
    assert token_counts[3] == 1  # in one doc
    assert token_counts[4] == 1  # in one doc
    assert doc_counts[2] == 2
    assert doc_counts[3] == 1
    assert doc_counts[4] == 1
    # idf from these stats
    idf = np.log((1 + n_docs) / (1 + doc_counts)) + 1
    assert idf[5] > idf[4] == idf[3] > idf[2]


def test_common_component_deterministic():
    from archive.embed.weighted import WeightedModel2VecEmbedder

    rng = np.random.default_rng(0)
    emb = rng.standard_normal((1000, 16)).astype(np.float32)
    ranks = np.arange(1, 1001, dtype=np.float64)
    a = WeightedModel2VecEmbedder._common_component(emb, ranks, 1000)
    b = WeightedModel2VecEmbedder._common_component(emb, ranks, 1000)
    assert np.array_equal(a, b)
    assert a.shape == (16,)
    assert np.linalg.norm(a) == pytest.approx(1.0, abs=1e-8)


@pytest.mark.slow
class TestWithModel:
    @pytest.fixture(scope="class")
    def sif(self):
        pytest.importorskip("model2vec")
        from archive.embed import get_embedder

        try:
            return get_embedder("sif")
        except Exception as exc:  # offline or hub unavailable
            pytest.skip(f"model unavailable: {exc}")

    def test_shape_norm_id(self, sif):
        v = sif.embed(["merhaba dünya", "hello world"])
        assert v.shape == (2, sif.dim) and v.dtype == np.float32
        assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
        assert sif.embedder_id.startswith("sif-a0.001@model2vec-")
        assert sif.embed([]).shape == (0, sif.dim)

    def test_determinism(self, sif):
        texts = ["I took a pottery class in Ankara", "Ankara'da seramik kursuna gittim"]
        a = sif.embed(texts)
        b = sif.embed(texts)
        assert np.array_equal(a, b)
        # batch independence: same text alone vs in a batch
        solo = sif.embed([texts[0]])
        assert np.allclose(a[0], solo[0], atol=1e-5)

    def test_weights_downweight_frequent_tokens(self, sif):
        w = sif._weights
        vocab = sif._base._model.tokenizer.get_vocab()
        frequent = w[vocab[","]]  # very frequent token
        rare = w[vocab["pottery"]] if "pottery" in vocab else w[-1]
        assert rare > frequent  # from Zipf on frequency-sorted vocab

    def test_differs_from_mean_pooling(self, sif):
        from archive.embed.model2vec import Model2VecEmbedder

        base = Model2VecEmbedder()
        text = ["The pottery workshop is near the Ankara castle"]
        assert not np.allclose(sif.embed(text), base.embed(text), atol=1e-3)

    def test_pc_variant(self):
        from archive.embed import get_embedder

        e = get_embedder("sif:a=0.0001:pc")
        v = e.embed(["hello world", "merhaba dünya"])
        assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
        assert e.embedder_id.startswith("sif-a0.0001-pc@")
        assert e._pc is not None and e._pc.shape == (e.dim,)

    def test_idf_variant(self):
        from archive.embed import get_embedder

        e = get_embedder("idf")
        v = e.embed(["pottery class in Ankara", "seramik kursu Ankara"])
        assert v.shape == (2, e.dim)
        assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
        assert np.array_equal(
            e.embed(["pottery class in Ankara"]), e.embed(["pottery class in Ankara"])
        )

    def test_cross_lingual(self, sif):
        a, b, c = sif.embed(
            ["Ankara Türkiye'nin başkentidir", "The capital of Turkey is Ankara", "Kedi süt içer"]
        )
        assert a @ b > a @ c
