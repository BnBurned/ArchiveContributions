"""Photo processor: CLIP ViT-B/32 (ONNX, quantized). A picture becomes a 512-number vector stored in
its own table; at question time the CLIP text encoder turns the question into a vector of the same
space. These vectors are never mixed with the text embedder's vectors. Questions should be English.

    embed_image(arr) -> (512,) float32, unit length
    embed_text(text) -> (512,) float32, unit length
    PHOTO_MIN_COS: the cosine a picture needs to count as a match (NOT CALIBRATED: a first guess
    confirmed on a handful of pictures only; see the notes)
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from archive.errors import ProcessorUnavailable
from archive.files import imaging, runtime
from archive.files.base import Deadline, Extraction
from archive.files.limits import DEFAULT, Limits

MODEL_ID = "clip-vit-base-patch32-quantized"
PHOTO_MIN_COS = 0.25  # not calibrated
PHOTO_MIN_COS_ASKED = 0.24  # when the question itself says photo / picture
PHOTO_MIN_COS_PLAIN = 0.28  # a question that is neither about a file nor about a photo
PHOTO_MARGIN = 0.01  # and this far above the median cosine of the user's pictures (3 or more pictures)
MAX_TOKENS = 77
_NORM = lambda v: v / max(float(np.linalg.norm(v)), 1e-9)  # noqa: E731


def preprocess(arr: np.ndarray, mean, std, size: int = 224) -> np.ndarray:
    """Shortest side to `size` (bicubic), centre crop, scale to [0,1], normalise: (1,3,size,size)."""
    h, w = arr.shape[:2]
    s = size / min(h, w)
    nw, nh = max(size, int(round(w * s))), max(size, int(round(h * s)))
    r = imaging.resize_rgb(arr, nw, nh, "bicubic")
    top, left = (nh - size) // 2, (nw - size) // 2
    r = r[top : top + size, left : left + size].astype(np.float32) / 255.0
    r = (r - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(r.transpose(2, 0, 1)[None])


class Clip:
    def __init__(self, base: Path | None = None) -> None:
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ProcessorUnavailable("photo search needs the tokenizers package: pip install tokenizers") from exc
        base = runtime.model_dir("clip") if base is None else base
        self.vis = runtime.session(base / "onnx/vision_model_quantized.onnx")
        self.txt = runtime.session(base / "onnx/text_model_quantized.onnx")
        self.tok = Tokenizer.from_file(str(base / "tokenizer.json"))
        pc = json.loads((base / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.mean, self.std = pc["image_mean"], pc["image_std"]
        self.size = int(pc["size"]["shortest_edge"])
        self.bos = self.tok.token_to_id("<|startoftext|>")
        self.eos = self.tok.token_to_id("<|endoftext|>")
        self.lock = threading.Lock()

    def image(self, arr: np.ndarray) -> np.ndarray:
        x = preprocess(arr, self.mean, self.std, self.size)
        with self.lock:
            v = self.vis.run(None, {self.vis.get_inputs()[0].name: x})[0][0]
        return _NORM(v.astype(np.float32))

    def text(self, text: str) -> np.ndarray:
        ids = [i for i in self.tok.encode(text.lower(), add_special_tokens=False).ids if i not in (self.bos, self.eos)]
        ids = [self.bos, *ids[: MAX_TOKENS - 2], self.eos]
        with self.lock:
            v = self.txt.run(None, {self.txt.get_inputs()[0].name: np.array([ids], np.int64)})[0][0]
        return _NORM(v.astype(np.float32))


_C: Clip | None = None
_CL = threading.Lock()


def clip() -> Clip:
    global _C
    with _CL:
        if _C is None:
            _C = Clip()
        return _C


def embed_image_file(path: str | Path, lim: Limits = DEFAULT, deadline: Deadline | None = None) -> np.ndarray:
    return clip().image(imaging.load_rgb(path, lim))


def embed_text(text: str) -> np.ndarray:
    return clip().text(text)


def empty_extraction() -> Extraction:
    return Extraction(info={"photo": MODEL_ID})
