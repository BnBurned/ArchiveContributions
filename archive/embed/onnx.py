"""Transformer sentence embedders on CPU via fastembed (ONNX).

get_embedder("fastembed:<model id>"), e.g.
"fastembed:sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2".
Multilingual models only for Archive memory (Turkish + English, R10).

Model cards specify query/passage prefixes. The model string can include them:
  "fastembed:model@query_prefix|passage_prefix"
If not specified, uses defaults from the table below.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from archive.errors import ConfigError

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Register models that fastembed doesn't ship natively
_CUSTOM_REGISTERED = False


def _register_custom_models():
    global _CUSTOM_REGISTERED
    if _CUSTOM_REGISTERED:
        return
    try:
        from fastembed import TextEmbedding
        from fastembed.common.model_description import ModelSource, PoolingType

        TextEmbedding.add_custom_model(
            "intfloat/multilingual-e5-base",
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf="intfloat/multilingual-e5-base"),
            dim=768,
            model_file="onnx/model.onnx",
            additional_files=None,
        )
        _CUSTOM_REGISTERED = True
    except Exception:
        pass


# Model card defaults (query_prefix, passage_prefix)
# Empty string means no prefix needed.
MODEL_PREFIXES: dict[str, tuple[str, str]] = {
    "google/embeddinggemma-300m": (
        "task: search result | query: ",
        "title: none | text: ",
    ),
    "intfloat/multilingual-e5-base": ("query: ", "passage: "),
    "intfloat/multilingual-e5-large": ("query: ", "passage: "),
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": ("", ""),
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": ("", ""),
    "BAAI/bge-small-en-v1.5": (
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
    "BAAI/bge-base-en-v1.5": (
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
    "BAAI/bge-large-en-v1.5": (
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
    "BAAI/bge-m3": ("", ""),
    "nomic-ai/nomic-embed-text-v1.5": ("search_query: ", "search_document: "),
    "snowflake/snowflake-arctic-embed-xs": (
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
    "snowflake/snowflake-arctic-embed-s": (
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
    "snowflake/snowflake-arctic-embed-m": (
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
    "snowflake/snowflake-arctic-embed-l": (
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
    "jinaai/jina-embeddings-v2-small-en": ("", ""),
    "jinaai/jina-embeddings-v2-base-en": ("", ""),
    "jinaai/jina-embeddings-v3": ("", ""),
    "mixedbread-ai/mxbai-embed-large-v1": (
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
    "thenlper/gte-base": ("", ""),
    "thenlper/gte-large": ("", ""),
}


class FastEmbedEmbedder:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        batch_size: int = 64,
        threads: int | None = None,
        query_prefix: str | None = None,
        passage_prefix: str | None = None,
    ):
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ConfigError("fastembed is not installed: pip install fastembed") from exc

        _register_custom_models()

        self.model_name = model
        self.batch_size = batch_size

        # Parse model@query_prefix|passage_prefix from the model string
        m = model
        qp = query_prefix
        dp = passage_prefix
        if "@" in m and "|" in m:
            m, rest = m.split("@", 1)
            qp, dp = rest.split("|", 1)
        elif "@" in m:
            m, qp = m.split("@", 1)

        self._model = TextEmbedding(m, threads=threads)
        self.dim = len(next(iter(self._model.embed(["dim probe"]))))

        # Resolve prefixes: explicit > model string > defaults > empty
        self.query_prefix = qp if qp is not None else MODEL_PREFIXES.get(m, ("", ""))[0]
        self.passage_prefix = dp if dp is not None else MODEL_PREFIXES.get(m, ("", ""))[1]

        self.embedder_id = f"fastembed@{m}:{self.dim}"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Encode as passages (documents)."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        prefixed = [self.passage_prefix + t for t in texts]
        v = np.asarray(
            list(self._model.embed(prefixed, batch_size=self.batch_size)),
            dtype=np.float32,
        )
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return v / norms

    def embed_query(self, texts: Sequence[str]) -> np.ndarray:
        """Encode as queries."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        prefixed = [self.query_prefix + t for t in texts]
        v = np.asarray(
            list(self._model.query_embed(prefixed, batch_size=self.batch_size)),
            dtype=np.float32,
        )
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return v / norms
