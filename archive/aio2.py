"""vB3.AIO.2 additions to the AIO switches: reranker levels and the plan they imply.

`reranker` is "off" (default), "light", "heavy", or the older true/false form:
  False / "off"  no cross-encoder.
  "light"        local MiniLM (onnx/model_qint8_arm64.onnx), small pool, chosen for speed.
  "tiny"         TinyBERT-L2 (cross-encoder/ms-marco-TinyBERT-L2-v2): the smallest and fastest level
                 (its effect on quality has not been measured).
  "heavy"        bge-reranker-base int8 (onnx/model_int8.onnx), larger and slower.
  True           the earlier AIO form ("custom"): any model directory or .onnx file given in
                 reranker_model, with reranker_pool and reranker_mode. Unchanged behaviour.
Each level has its own model directory, pool size and mode (reranker_tiny_*, reranker_light_*,
reranker_heavy_*). The ONNX file of light and tiny depends on the CPU: model_qint8_arm64.onnx on ARM,
model_quint8_avx2.onnx elsewhere (chosen with platform.machine()); heavy is the same everywhere.
Directory order: the setting, else the environment variable (either one is used alone), else the
models directory (archive/modelhome.py), else the development folder.
An empty *_model means the default directory (environment variable ARCHIVE_RERANKER_LIGHT_DIR /
ARCHIVE_RERANKER_HEAVY_DIR, else <gelistirme>/modeller/minilm and .../bge-reranker-base).
Nothing is ever downloaded and a missing model never falls back to another level: it raises
SettingError naming the expected files and the setting.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LEVELS = ("off", "light", "heavy", "tiny")
MODELS_DIR = Path(__file__).resolve().parents[2] / "modeller"
DEFAULT_DIR = {"light": MODELS_DIR / "minilm", "heavy": MODELS_DIR / "bge-reranker-base",
               "tiny": MODELS_DIR / "tinybert-l2"}
ENV_DIR = {"light": "ARCHIVE_RERANKER_LIGHT_DIR", "heavy": "ARCHIVE_RERANKER_HEAVY_DIR",
           "tiny": "ARCHIVE_RERANKER_TINY_DIR"}
CATALOGUE_NAME = {"light": "minilm", "heavy": "bge-reranker-base", "tiny": "tinybert-l2"}
ARM = ("arm64", "aarch64", "armv8l")


def onnx_file(level: str, machine: str | None = None) -> str:
    """ONNX file of a level on this CPU (`machine`: platform.machine() by default)."""
    if level == "heavy":
        return "onnx/model_int8.onnx"
    arm = (machine or platform.machine()).lower() in ARM
    return "onnx/model_qint8_arm64.onnx" if arm else "onnx/model_quint8_avx2.onnx"


ONNX_FILE = {lv: onnx_file(lv) for lv in ("light", "tiny", "heavy")}
HEAVY_SOURCE = "Xenova/bge-reranker-base (onnx/model_int8.onnx, tokenizer.json, config.json)"  # kept for reference


@dataclass(frozen=True)
class RerankerPlan:
    level: str  # "light" | "heavy" | "custom"
    model: str  # directory or .onnx file as configured ("" = default directory)
    pool: int
    mode: str
    setting: str  # name of the setting that holds the model path


def level_of(s: dict[str, Any]) -> str:
    """"off" | "light" | "heavy" | "custom" (the older reranker = true form)."""
    v = s["reranker"]
    return "custom" if v is True else "off" if v is False else v


def plan(s: dict[str, Any]) -> RerankerPlan | None:
    lv = level_of(s)
    if lv == "off":
        return None
    if lv == "custom":
        return RerankerPlan("custom", s["reranker_model"], s["reranker_pool"], s["reranker_mode"],
                            "reranker_model")
    return RerankerPlan(lv, s[f"reranker_{lv}_model"], s[f"reranker_{lv}_pool"],
                        s[f"reranker_{lv}_mode"], f"reranker_{lv}_model")


def model_files(p: RerankerPlan) -> tuple[str, str]:
    """(onnx file, tokenizer.json) for a plan; SettingError (vb3_aio) if anything is missing."""
    from archive.vb3_aio import SettingError, find_cross_encoder

    if p.level == "custom":
        return find_cross_encoder(p.model)
    from archive import modelhome as mh

    onnx_rel = onnx_file(p.level)
    need_files = (onnx_rel, "tokenizer.json")
    explicit = p.model or os.environ.get(ENV_DIR[p.level])
    if explicit:  # the setting, else the environment variable: only that directory
        cands = [Path(explicit).expanduser()]
    else:  # models directory, then the development folder
        cands = [mh.models_dir() / CATALOGUE_NAME[p.level], DEFAULT_DIR[p.level]]
    base = next((c for c in cands if mh.has_files(c, need_files)), cands[0])
    need = f"{base}/{onnx_rel} and {base}/tokenizer.json"
    src = f" (the {p.level} model is never downloaded automatically; download it with: {mh.download_hint(CATALOGUE_NAME[p.level])})"
    where = f"reranker='{p.level}' needs {need}; set {p.setting} to the model directory{src}"
    if not base.is_dir():
        raise SettingError(f"{where}. Directory {base} does not exist")
    onnx, tok = base / onnx_rel, base / "tokenizer.json"
    missing = [str(f) for f in (onnx, tok) if not f.is_file()]
    if missing:
        raise SettingError(f"{where}. Missing: {', '.join(missing)}")
    return str(onnx), str(tok)
