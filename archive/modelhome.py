"""Where Archive looks for model files, and which repositories the names stand for.

Standard library only. Nothing here downloads: `python -m archive.models download NAME`
is the only thing that writes model files (archive/models.py).

Lookup order of every loader, first hit wins:
  1. the explicit setting of that loader (a path in the settings, or the environment variable
     ARCHIVE_MODEL_<NAME>_DIR, e.g. ARCHIVE_MODEL_GEMMA_8_DIR);
  2. the models directory: ARCHIVE_MODELS_DIR, else ~/.cache/archive-models, then <name>;
  3. the loader's older default (Hugging Face cache, the development folder).
A name that is found nowhere raises ConfigError that names the download command.
"""

from __future__ import annotations

import os
from pathlib import Path

from archive.errors import ConfigError

ENV_MODELS_DIR = "ARCHIVE_MODELS_DIR"

# catalogue name -> (Hugging Face repository, pinned revision)
REPOS: dict[str, tuple[str, str]] = {
    "gemma": ("onnx-community/embeddinggemma-300m-ONNX", "5090578d9565bb06545b4552f76e6bc2c93e4a66"),
    "minilm": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
    "tinybert-l2": ("cross-encoder/ms-marco-TinyBERT-L2-v2", "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc"),
    "bge-reranker-base": ("Xenova/bge-reranker-base", "280bcc27a84e0b898c251e06fddb25171bd9b101"),
    "paddleocr": ("monkt/paddleocr-onnx", "7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65"),
    "whisper-base": ("onnx-community/whisper-base", "27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c"),
    "clip": ("Xenova/clip-vit-base-patch32", "6b7c523703ae26e39be4b03774966f8571c7f523"),
}
# Built on this machine or shipped with the package, never downloaded (archive/quantize.py).
CONVERTED: dict[str, int] = {"gemma-8": 8}
# full licence texts that go into every converted folder
LICENSE_FILES = ("GEMMA_TERMS.txt", "GEMMA_PROHIBITED_USE_POLICY.txt")
MARKER = "quantization.json"  # in a converted folder: {"bits": 8, ...}
SHIPPED_DIR = Path(__file__).resolve().parent.parent / "models"  # beside the archive package


def models_dir() -> Path:
    return Path(os.environ.get(ENV_MODELS_DIR) or Path.home() / ".cache" / "archive-models").expanduser()


def env_name(name: str) -> str:
    return "ARCHIVE_MODEL_" + name.upper().replace("-", "_") + "_DIR"


def download_hint(name: str) -> str:
    """The command that puts the model on this machine."""
    if name in CONVERTED:
        return f"python -m archive.models quantize gemma {CONVERTED[name]}"
    return f"python -m archive.models download {name}"


def has_files(base: Path, files) -> bool:
    return base.is_dir() and all((base / f).is_file() for f in files)


def local_dir(name: str, files, explicit: str | os.PathLike | None = None) -> Path | None:
    """The directory of `name` holding all of `files`: explicit path, environment variable,
    then the models directory. None if none of them has the files."""
    for base in (explicit, os.environ.get(env_name(name))):
        if base:
            p = Path(base).expanduser()
            if has_files(p, files):
                return p
            raise ConfigError(
                f"{name}: {p} does not hold {', '.join(files)} "
                f"(set by {'the setting' if base is explicit else env_name(name)})"
            )
    p = models_dir() / name
    return p if has_files(p, files) else None


def converted_dir(name: str, files) -> Path | None:
    """A converted model: environment variable, models directory, then the shipped folder."""
    found = local_dir(name, files)
    if found is None and has_files(SHIPPED_DIR / name, files):
        return SHIPPED_DIR / name
    return found


def hf_cache_root() -> Path:
    """The Hugging Face hub cache, found the way huggingface_hub does (no import needed)."""
    env = os.environ
    if env.get("HF_HUB_CACHE"):
        return Path(env["HF_HUB_CACHE"]).expanduser()
    home = env.get("HF_HOME") or str(Path(env.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "huggingface")
    return Path(home).expanduser() / "hub"


def hf_cache_dir(name: str, files=()) -> Path | None:
    """The pinned revision in the local Hugging Face cache if it holds `files`; no network and
    no import of huggingface_hub (an incomplete snapshot is fine as long as `files` are there)."""
    repo, rev = REPOS[name]
    p = hf_cache_root() / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
    return p if has_files(p, files) else None


def missing(name: str, what: str = "model") -> ConfigError:
    if name in CONVERTED:
        return ConfigError(
            f"{what} {name!r} ({CONVERTED[name]} bit) is not on this machine. Build it: download "
            f"its 32-bit source with python -m archive.models download gemma, then: "
            f"{download_hint(name)}  (files go to {models_dir()}; "
            f"or set {env_name(name)} to a copy)"
        )
    repo, rev = REPOS[name]
    return ConfigError(
        f"{what} {name!r} ({repo}, revision {rev[:7]}) is not on this machine and is never "
        f"downloaded automatically. Download it with: {download_hint(name)}  "
        f"(files go to {models_dir()}; or set {env_name(name)} to a local copy)"
    )
