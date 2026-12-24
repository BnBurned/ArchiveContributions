"""Where the embedding model runs: CPU, NVIDIA CUDA or an Apple GPU (setting `device`).

Nothing here chooses the model file; it only opens sessions for the file it is given.
"auto": with CUDA in onnxruntime, the GPU if it really starts and beats the CPU in a short race.
On Apple silicon with mlx installed, 32 bit gemma runs on MLX (archive/embed/mlx_gemma.py) and
8 bit on the CPU. "gpu" takes CUDA without a race and warns when there is no usable GPU. "mlx"
takes the Apple GPU at either precision and warns when that is not possible. A GPU session is
compared with the CPU on a probe text first. CoreML is not used: it was slower than the CPU with
this model.
"""

from __future__ import annotations

import importlib.util
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from archive.embed import mlx_gemma
from archive.errors import ConfigError

DEVICES = ("auto", "cpu", "gpu", "mlx")
CPU_EP = "CPUExecutionProvider"
CUDA_EP = "CUDAExecutionProvider"
MIN_COSINE = 0.999


def check_wish(wish: str) -> str:
    if wish not in DEVICES:
        raise ConfigError(f"device: {wish!r} is not one of {list(DEVICES)}")
    return wish


def mlx_installed() -> bool:
    """Apple silicon with the mlx package; nothing is imported."""
    return (sys.platform == "darwin" and platform.machine() == "arm64"
            and importlib.util.find_spec("mlx") is not None)


def kind_for(ort, wish: str, bits: int = 8) -> str:
    """What to try for the wish: "cpu", "cuda" or "mlx"."""
    if check_wish(wish) == "cpu":
        return "cpu"
    if wish == "mlx":
        why = mlx_gemma.unavailable()
        if why is None:
            return "mlx"
        warnings.warn(f"device='mlx': {why}, using the CPU", stacklevel=2)
        return "cpu"
    if CUDA_EP in ort.get_available_providers():
        return "cuda"
    if wish == "gpu":
        warnings.warn("device='gpu': onnxruntime offers no usable GPU here, using the CPU", stacklevel=2)
        return "cpu"
    return "mlx" if bits == 32 and mlx_installed() else "cpu"


def cpu_session(ort, path: Path, threads: int | None):
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), opts, providers=[CPU_EP])


def check_probe(out, ref: np.ndarray) -> None:
    """Every row of `out` must be finite and point where the CPU vector `ref` points."""
    out = np.asarray(out, dtype=np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError("non-finite output")
    cos = out @ ref / (np.linalg.norm(out, axis=1) * np.linalg.norm(ref) + 1e-12)
    if not (cos > MIN_COSINE).all():
        raise RuntimeError(f"output differs from the CPU (cosine {cos.min():.4f})")


def cuda_session(ort, path: Path, threads: int | None, probe: dict, ref: np.ndarray):
    """A probed CUDA session; raises when it does not really work."""
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(path), opts, providers=[CUDA_EP, CPU_EP])
    if sess.get_providers()[0] != CUDA_EP:  # onnxruntime falls back silently
        raise RuntimeError("CUDA did not start (driver or CUDA libraries missing)")
    check_probe(sess.run(None, probe)[1], ref)
    return sess


def mlx_session(path: Path, probe: dict, ref: np.ndarray):
    """A probed and warmed up MLX session; raises when it does not really work."""
    sess = mlx_gemma.Session(path)
    check_probe(sess.run(None, probe)[1], ref)
    sess.warm_up()
    return sess


def seconds(sess, feeds: list[dict], rounds: int = 3) -> float:
    """Best time of `sess` for all `feeds`, after one run that is not counted."""
    best = float("inf")
    for i in range(rounds + 1):
        t = time.perf_counter()
        for feed in feeds:
            sess.run(None, feed)
        if i:
            best = min(best, time.perf_counter() - t)
    return best
