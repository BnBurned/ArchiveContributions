"""Helpers of the vB4.2 tests (hashing embedder: no text model needed)."""
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
import vb42_gen as G  # noqa: E402,F401
from archive.vb42 import Archive  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODELS = Path(os.environ.get("ARCHIVE_MODELS_DIR") or ROOT.parent / "modeller")
CFG = {"preset": "documents", "embedder": "hashing"}


def mk(path=None, config=None, **kw):
    cfg = dict(CFG)
    cfg.update(config or {})
    return Archive.open(None if path is None else str(path), config=cfg, **kw)


def raw_has(path, needle: str) -> bool:
    """The text anywhere in the memory file, its -wal/-shm or under <path>.files?"""
    b = needle.encode()
    for f in glob.glob(str(path) + "*"):
        p = Path(f)
        if p.is_dir():
            for q in p.rglob("*"):
                if q.is_file() and b in q.read_bytes():
                    return True
        elif b in p.read_bytes():
            return True
    return False


def have_models(*names) -> bool:
    need = {"ocr": "paddleocr/detection/v3/det.onnx", "audio": "whisper-base/onnx/encoder_model_quantized.onnx",
            "photo": "clip/onnx/vision_model_quantized.onnx"}
    return all((MODELS / need[n]).is_file() for n in names)
