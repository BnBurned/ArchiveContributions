"""Embedders. Archive owns its embedding model (R10).

get_embedder(name): "gemma" (DEFAULT_EMBEDDER since v6, ADR-0017: EmbeddingGemma-300m,
archive.embed.gemma, optional extra `embed`), "hashing" (no deps, deterministic, for
tests and demos) or "model2vec" (optional extra `embed`, v1-v5). Names starting with
"sif"/"idf" give frequency-weighted model2vec pooling (archive.embed.weighted,
T-121); "idf" additionally needs reference_texts=<fixed reference corpus>.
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
    if name == "model2vec":
        try:
            from archive.embed.model2vec import Model2VecEmbedder
        except ImportError as exc:  # module or optional dependency missing
            raise ConfigError(
                "model2vec embedder needs the optional extra: pip install -e '.[embed]'"
            ) from exc
        return Model2VecEmbedder(**kwargs)
    if name in ("potion-2m", "potion-8m", "potion-32m"):
        try:
            from archive.embed.model2vec import small_embedder
        except ImportError as exc:
            raise ConfigError(f"{name} needs the optional extra: pip install -e '.[embed]'") from exc
        return small_embedder(name, **kwargs)
    if name.startswith(("sif", "idf")):
        try:
            from archive.embed.weighted import embedder_from_name
        except ImportError as exc:  # module or optional dependency missing
            raise ConfigError(
                "weighted embedder needs the optional extra: pip install -e '.[embed]'"
            ) from exc
        return embedder_from_name(name, **kwargs)
    if name.startswith("fastembed"):
        from archive.embed.onnx import DEFAULT_MODEL, FastEmbedEmbedder

        model = name.partition(":")[2] or DEFAULT_MODEL
        return FastEmbedEmbedder(model, **kwargs)
    raise ConfigError(f"unknown embedder: {name!r}")


__all__ = ["DEFAULT_EMBEDDER", "HashingEmbedder", "embed_queries", "get_embedder"]
