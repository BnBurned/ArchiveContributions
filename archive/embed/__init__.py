"""Embedders. Archive owns its embedding model (R10).

get_embedder(name): "gemma" (the default: EmbeddingGemma-300m, archive.embed.gemma,
optional extra `embed`), "hashing" (no model, deterministic; for tests only) or
"fastembed[:model]" (archive.embed.onnx).
"""

from collections.abc import Sequence

import numpy as np

from archive.embed.hashing import HashingEmbedder
from archive.errors import ConfigError


def embed_queries(embedder, texts: Sequence[str]) -> np.ndarray:
    """Vectors for search text. Embedders with separate query and document prompts
    (EmbeddingGemma) expose `embed_query`; for the others queries embed like memories."""
    fn = getattr(embedder, "embed_query", None)
    return fn(texts) if fn is not None else embedder.embed(texts)


DEFAULT_EMBEDDER = "gemma"


def get_embedder(name: str = DEFAULT_EMBEDDER, **kwargs):
    if name == "gemma":
        from archive.embed.gemma import GemmaEmbedder

        return GemmaEmbedder(**kwargs)
    if name == "hashing":
        return HashingEmbedder(**kwargs)
    if name.startswith("fastembed"):
        from archive.embed.onnx import DEFAULT_MODEL, FastEmbedEmbedder

        model = name.partition(":")[2] or DEFAULT_MODEL
        return FastEmbedEmbedder(model, **kwargs)
    raise ConfigError(f"unknown embedder: {name!r}")


__all__ = ["DEFAULT_EMBEDDER", "HashingEmbedder", "embed_queries", "get_embedder"]
