"""`get_embedder` of the evals: the product's embedders plus the static model2vec ones of the
paper's baselines ("model2vec", "potion-2m", "potion-8m", "potion-32m", "sif..."/"idf...").

Their model files are looked for in ARCHIVE_MODEL_<NAME>_DIR, the models directory and the
Hugging Face cache; nothing is downloaded. Needs `pip install model2vec`.
"""

from __future__ import annotations

from archive import embed
from archive import modelhome as mh
from archive.errors import ConfigError

# name -> (Hugging Face repository, pinned revision)
MODELS = {
    "potion-2m": ("minishlab/potion-base-2M", "389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da"),
    "potion-8m": ("minishlab/potion-base-8M", "bf8b056651a2c21b8d2565580b8569da283cab23"),
    "potion-32m": ("minishlab/potion-retrieval-32M", "6fc8051fab2a1e0ee76689cf08c853792ac285e7"),
    "potion": ("minishlab/potion-multilingual-128M", "73908c3438cf03b6a01bcb9611d62b23d0726f08"),
}
FILES = ("model.safetensors", "config.json", "tokenizer.json")


def model_dir(name: str) -> str:
    repo, rev = MODELS[name]
    cached = mh.hf_cache_root() / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
    found = mh.local_dir(name, FILES) or (cached if mh.has_files(cached, FILES) else None)
    if found is None:
        raise ConfigError(
            f"model {name!r} is not on this machine. Get it with: huggingface-cli download "
            f"{repo} --revision {rev} (or set {mh.env_name(name)} to a local copy)"
        )
    return str(found)


def get_embedder(name: str = embed.DEFAULT_EMBEDDER, **kwargs):
    if name == "model2vec" or name in MODELS:
        from evals.model2vec import Model2VecEmbedder

        if name == "model2vec":
            return Model2VecEmbedder(**kwargs)
        return Model2VecEmbedder(MODELS[name][0], path=model_dir(name), **kwargs)
    if name.startswith(("sif", "idf")):
        from evals.weighted import embedder_from_name

        return embedder_from_name(name, **kwargs)
    if name == "gemma":
        kwargs.setdefault("bits", 32)  # the baselines were measured on the 32-bit export
    return embed.get_embedder(name, **kwargs)
