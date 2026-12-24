"""Model2VecEmbedder: static multilingual embeddings (CPU, no torch), for the paper's baselines.

Default model minishlab/potion-multilingual-128M (256-dim). Needs `pip install model2vec`.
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
        if path is None and model == DEFAULT_MODEL:  # local files only; never the network
            from evals.embedders import model_dir

            path = model_dir("potion")
        self.model_name = model
        try:
            from model2vec import StaticModel
        except ImportError as exc:
            raise ConfigError("model2vec is not installed: pip install model2vec") from exc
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
