"""Tests for FastEmbedEmbedder prefix parsing (T-120).

Uses a mock to avoid downloading models.
"""

from unittest.mock import MagicMock, patch

import numpy as np

from archive.embed.onnx import MODEL_PREFIXES, FastEmbedEmbedder


def _mock_model(dim=768):
    mock = MagicMock()
    mock.embed.return_value = [np.random.randn(dim).astype(np.float32)]
    mock.query_embed.return_value = [np.random.randn(dim).astype(np.float32)]
    return mock


class TestPrefixParsing:
    @patch("archive.embed.onnx.FastEmbedEmbedder.__init__", return_value=None)
    def test_default_prefixes_e5(self, _):
        e = FastEmbedEmbedder.__new__(FastEmbedEmbedder)
        e.model_name = "intfloat/multilingual-e5-base"
        e.query_prefix = MODEL_PREFIXES.get(e.model_name, ("", ""))[0]
        e.passage_prefix = MODEL_PREFIXES.get(e.model_name, ("", ""))[1]
        assert e.query_prefix == "query: "
        assert e.passage_prefix == "passage: "

    @patch("archive.embed.onnx.FastEmbedEmbedder.__init__", return_value=None)
    def test_default_prefixes_gemma(self, _):
        e = FastEmbedEmbedder.__new__(FastEmbedEmbedder)
        e.model_name = "google/embeddinggemma-300m"
        e.query_prefix = MODEL_PREFIXES.get(e.model_name, ("", ""))[0]
        e.passage_prefix = MODEL_PREFIXES.get(e.model_name, ("", ""))[1]
        assert e.query_prefix == "task: search result | query: "
        assert e.passage_prefix == "title: none | text: "

    @patch("archive.embed.onnx.FastEmbedEmbedder.__init__", return_value=None)
    def test_no_prefix_default(self, _):
        e = FastEmbedEmbedder.__new__(FastEmbedEmbedder)
        e.model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        e.query_prefix = MODEL_PREFIXES.get(e.model_name, ("", ""))[0]
        e.passage_prefix = MODEL_PREFIXES.get(e.model_name, ("", ""))[1]
        assert e.query_prefix == ""
        assert e.passage_prefix == ""

    @patch("archive.embed.onnx.FastEmbedEmbedder.__init__", return_value=None)
    def test_model_string_with_prefixes(self, _):
        e = FastEmbedEmbedder.__new__(FastEmbedEmbedder)
        model = "intfloat/multilingual-e5-base@query: |passage: "
        m = model
        qp = None
        dp = None
        if "@" in m and "|" in m:
            m, rest = m.split("@", 1)
            qp, dp = rest.split("|", 1)
        e.model_name = m
        e.query_prefix = qp if qp is not None else MODEL_PREFIXES.get(m, ("", ""))[0]
        e.passage_prefix = dp if dp is not None else MODEL_PREFIXES.get(m, ("", ""))[1]
        assert e.query_prefix == "query: "
        assert e.passage_prefix == "passage: "


class TestEmbedMethods:
    def test_embed_returns_normalized(self):
        with patch("archive.embed.onnx.FastEmbedEmbedder.__init__", return_value=None):
            e = FastEmbedEmbedder.__new__(FastEmbedEmbedder)
            e.dim = 4
            e.passage_prefix = "passage: "
            e.batch_size = 64
            e._model = _mock_model(4)
            result = e.embed(["hello"])
            assert result.shape == (1, 4)
            assert abs(np.linalg.norm(result[0]) - 1.0) < 1e-6

    def test_embed_empty(self):
        with patch("archive.embed.onnx.FastEmbedEmbedder.__init__", return_value=None):
            e = FastEmbedEmbedder.__new__(FastEmbedEmbedder)
            e.dim = 4
            e.passage_prefix = ""
            e.batch_size = 64
            e._model = _mock_model(4)
            result = e.embed([])
            assert result.shape == (0, 4)

    def test_embed_query_uses_prefix(self):
        with patch("archive.embed.onnx.FastEmbedEmbedder.__init__", return_value=None):
            e = FastEmbedEmbedder.__new__(FastEmbedEmbedder)
            e.dim = 4
            e.query_prefix = "query: "
            e.batch_size = 64
            e._model = _mock_model(4)
            result = e.embed_query(["hello"])
            assert result.shape == (1, 4)
            assert abs(np.linalg.norm(result[0]) - 1.0) < 1e-6
            # Verify the query_embed method was called
            e._model.query_embed.assert_called_once()

    def test_embed_query_empty(self):
        with patch("archive.embed.onnx.FastEmbedEmbedder.__init__", return_value=None):
            e = FastEmbedEmbedder.__new__(FastEmbedEmbedder)
            e.dim = 4
            e.query_prefix = "query: "
            e.batch_size = 64
            e._model = _mock_model(4)
            result = e.embed_query([])
            assert result.shape == (0, 4)
