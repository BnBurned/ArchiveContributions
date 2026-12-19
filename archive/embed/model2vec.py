"""Model2VecEmbedder: static multilingual embeddings (CPU, no torch).

Default model minishlab/potion-multilingual-128M (256-dim). Optional extra:
pip install -e ".[embed]". Observed 2026-11-15: TR/EN paraphrase cosine 0.726,
unrelated sentence 0.06 to 0.11.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from archive.errors import ConfigError

DEFAULT_MODEL = "minishlab/potion-multilingual-128M"


class Model2VecEmbedder:
    def __init__(self, model: str = DEFAULT_MODEL, *, path: str | None = None) -> None:
        """`model`: repository name (it is the embedder id, so vectors of two models never
        mix); `path`: a local directory to load it from instead of the Hugging Face cache."""
        try:
            from model2vec import StaticModel
        except ImportError as exc:
            raise ConfigError("model2vec is not installed: pip install -e '.[embed]'") from exc
        if path is None and model == DEFAULT_MODEL:  # models directory, then the local HF cache; never the network
            from archive import modelhome as mh

            found = mh.local_dir("potion", mh.MODEL2VEC_FILES) or mh.hf_cache_dir("potion", mh.MODEL2VEC_FILES)
            if found is None:
                raise mh.missing("potion", "embedder")
            path = str(found)
        self.model_name = model
        self._model = StaticModel.from_pretrained(path or model)
        self.dim = int(self._model.dim)
        self.embedder_id = f"model2vec@{model}:{self.dim}"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        v = np.asarray(self._model.encode(list(texts)), dtype=np.float32)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return v / norms


def small_embedder(alias: str) -> Model2VecEmbedder:
    """potion-2m, potion-8m, potion-32m (English) or potion (multilingual, models directory
    first): from an explicit directory, the models directory or the local Hugging Face cache.
    A model that is not there raises ConfigError naming the download command; no network."""
    from archive import modelhome as mh

    repo, _ = mh.REPOS[alias]
    path = mh.local_dir(alias, mh.MODEL2VEC_FILES) or mh.hf_cache_dir(alias, mh.MODEL2VEC_FILES)
    if path is None:
        raise mh.missing(alias, "embedder")
    return Model2VecEmbedder(repo, path=str(path))
