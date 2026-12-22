"""Model2VecEmbedder: static multilingual embeddings (CPU, no torch).

Default model minishlab/potion-multilingual-128M (256-dim). Optional extra:
pip install -e ".[embed]". Observed 2026-11-15: TR/EN paraphrase cosine 0.726,
unrelated sentence 0.06 to 0.11.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence

import numpy as np

from archive.errors import ConfigError

LOADERS = ("lean", "library")

DEFAULT_MODEL = "minishlab/potion-multilingual-128M"


class Model2VecEmbedder:
    def __init__(self, model: str = DEFAULT_MODEL, *, path: str | None = None, loader: str | None = None) -> None:
        """`model`: repository name (it is the embedder id, so vectors of two models never
        mix); `path`: a local directory to load it from instead of the Hugging Face cache.
        `loader`: "lean" (default; the embedding table is memory-mapped, see potion_lean.py) or
        "library" (model2vec's own loader). Also settable with ARCHIVE_POTION_LOADER. The lean
        loader falls back to the library, with a RuntimeWarning, when the model files are not in
        the layout it was checked against."""
        loader = loader or os.environ.get("ARCHIVE_POTION_LOADER") or "lean"
        if loader not in LOADERS:
            raise ConfigError(f"potion loader must be one of {LOADERS}, not {loader!r}")
        if path is None and model == DEFAULT_MODEL:  # models directory, then the local HF cache; never the network
            from archive import modelhome as mh

            found = mh.local_dir("potion", mh.MODEL2VEC_FILES) or mh.hf_cache_dir("potion", mh.MODEL2VEC_FILES)
            if found is None:
                raise mh.missing("potion", "embedder")
            path = str(found)
        self.model_name = model
        self.loader = "library"
        self._model = None
        if loader == "lean" and path is not None:
            try:
                from archive.embed.potion_lean import LayoutUnexpected, LeanStaticModel

                self._model = LeanStaticModel.load(path)
                self.loader = "lean"
            except (LayoutUnexpected, ImportError) as exc:
                warnings.warn(f"potion lean loader not used ({exc}); using the model2vec library",
                              RuntimeWarning, stacklevel=2)
        if self._model is None:
            try:
                from model2vec import StaticModel
            except ImportError as exc:
                raise ConfigError("model2vec is not installed: pip install -e '.[embed]'") from exc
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


def small_embedder(alias: str, loader: str | None = None) -> Model2VecEmbedder:
    """potion-2m, potion-8m, potion-32m (English) or potion (multilingual, models directory
    first): from an explicit directory, the models directory or the local Hugging Face cache.
    A model that is not there raises ConfigError naming the download command; no network."""
    from archive import modelhome as mh

    repo, _ = mh.REPOS[alias]
    path = mh.local_dir(alias, mh.MODEL2VEC_FILES) or mh.hf_cache_dir(alias, mh.MODEL2VEC_FILES)
    if path is None:
        raise mh.missing(alias, "embedder")
    return Model2VecEmbedder(repo, path=str(path), loader=loader)
