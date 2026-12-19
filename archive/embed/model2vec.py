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
    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        try:
            from model2vec import StaticModel
        except ImportError as exc:
            raise ConfigError("model2vec is not installed: pip install -e '.[embed]'") from exc
        self.model_name = model
        self._model = StaticModel.from_pretrained(model)
        self.dim = int(self._model.dim)
        self.embedder_id = f"model2vec@{model}:{self.dim}"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        v = np.asarray(self._model.encode(list(texts)), dtype=np.float32)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return v / norms
