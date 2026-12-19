"""Finding model files and opening ONNX sessions for the file processors (lazy imports)."""

from __future__ import annotations

import threading
from pathlib import Path

from archive import modelhome as mh
from archive.errors import ConfigError, ProcessorUnavailable

NEEDS = {  # catalogue name -> files the code really reads
    "paddleocr": ("detection/v3/det.onnx", "languages/latin/rec.onnx", "languages/latin/dict.txt"),
    "whisper-base": ("onnx/encoder_model_quantized.onnx", "onnx/decoder_model_merged_quantized.onnx",
                     "tokenizer.json", "generation_config.json", "preprocessor_config.json"),
    "clip": ("onnx/vision_model_quantized.onnx", "onnx/text_model_quantized.onnx", "tokenizer.json",
             "preprocessor_config.json"),
}
HINT = {"paddleocr": "ocr", "whisper-base": "audio", "clip": "photo"}
_LOCK = threading.Lock()
_SESSIONS: dict[str, object] = {}


def model_dir(name: str) -> Path:
    try:
        p = mh.local_dir(name, NEEDS[name])
    except ConfigError as exc:
        raise ProcessorUnavailable(str(exc)) from exc
    if p is None:
        raise ProcessorUnavailable(
            f"model {name!r} is not on this machine and is never downloaded automatically. Download it with: "
            f"python -m archive.vb42 download --files {HINT[name]}  (files go to {mh.models_dir()}; or set {mh.env_name(name)})")
    return p


def model_present(name: str) -> bool:
    try:
        return mh.local_dir(name, NEEDS[name]) is not None
    except ConfigError:
        return False


def session(path: str | Path, threads: int = 0):
    """One shared ONNX Runtime CPU session per file."""
    key = str(path)
    with _LOCK:
        s = _SESSIONS.get(key)
        if s is None:
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise ProcessorUnavailable("this processor needs onnxruntime: pip install onnxruntime") from exc
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            if threads:
                opts.intra_op_num_threads = threads
            s = ort.InferenceSession(key, opts, providers=["CPUExecutionProvider"])
            _SESSIONS[key] = s
        return s


def drop_sessions() -> None:
    with _LOCK:
        _SESSIONS.clear()
