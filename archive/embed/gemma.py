"""EmbeddingGemma-300m on CPU through ONNX Runtime (ADR-0017).

Archive's default embedder since v6. Multilingual (R10), 768 dimensions, separate
prompts for memories (documents) and queries, as on the model card:

    memory  "title: none | text: <text>"          -> embed()
    query   "task: search result | query: <text>"  -> embed_query()

Limbo and `ltm_search` call `embed_query` for the text they search with when an
embedder has it; stored vectors always come from `embed`. The ONNX export
(onnx-community/embeddinggemma-300m-ONNX, pinned revision) includes the pooling and
projection layers; its second output is the sentence embedding. It runs on the CPU unless
`device` says otherwise (archive/embed/device.py); the vectors agree to float noise, so the
device is not part of `embedder_id`. The precision (8 bit: the folder built by
archive/quantize.py) is, because the vectors of the raw 32-bit export differ.

Dependencies: onnxruntime, tokenizers, huggingface_hub (extra `embed`), all with
win-arm64 wheels (checked 2026-12-08). Not fastembed: one of its dependencies
(py-rust-stemmers) has no win-arm64 wheel. Vectors match fastembed's to float noise.
"""

from __future__ import annotations

import json
import os
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from archive.embed import device as dev
from archive.embed import mlx_gemma
from archive.errors import ConfigError
from archive.shorten import shorten

REPO = "onnx-community/embeddinggemma-300m-ONNX"
REVISION = "5090578d9565bb06545b4552f76e6bc2c93e4a66"
FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "onnx/model.onnx",
    "onnx/model.onnx_data",
]
QUERY_PREFIX = "task: search result | query: "
DOC_PREFIX = "title: none | text: "
SIZES = (768, 512, 256, 128)  # EmbeddingGemma is trained so that a prefix of its vector works alone
PROBE = "Archive device probe: the cat sleeps on the windowsill."


def _onnx_file(root: Path) -> Path:
    return root / "onnx" / "model.onnx"


def _model_dir(model_dir: str | os.PathLike | None, bits: int = 8) -> Path:
    if model_dir is not None:
        return Path(model_dir)
    from archive import modelhome as mh  # explicit env dir, models directory, local HF cache; never the network

    name = "gemma" if bits == 32 else f"gemma-{bits}"
    if bits == 32:
        found = mh.local_dir(name, FILES) or mh.hf_cache_dir(name, FILES)
    else:
        found = mh.converted_dir(name, [*FILES, mh.MARKER])
    if found is None:
        raise mh.missing(name, "embedder")
    return found


def _check_bits(root: Path, bits: int) -> None:
    """A folder holds the precision asked for (vectors of two precisions are never mixed)."""
    from archive.modelhome import MARKER

    path = root / MARKER
    have = json.loads(path.read_text(encoding="utf-8"))["bits"] if path.is_file() else 32
    if have != bits:
        raise ConfigError(f"gemma: {root} holds the {have} bit model, not the {bits} bit one")


class GemmaEmbedder:
    """`get_embedder("gemma")`. `model_dir`: a local copy of the model (else the shipped or built
    gemma-8 folder; a missing model raises ConfigError naming the commands that build it; nothing
    is ever fetched while opening). `device`: "cpu", "auto", "gpu" or "mlx"; the attribute
    `device` says what is really used ("cpu", "cuda" or "mlx"). `bits`: 8 (default), or 32 for
    the raw export (`gemma_bits = 32`, archive/quantize.py, evals/). `size`: numbers kept per
    vector (`vector_size`). Each precision and size has its own `embedder_id`."""

    _bits = 8

    def __init__(
        self,
        model_dir: str | os.PathLike | None = None,
        *,
        batch_size: int = 16,
        threads: int | None = None,
        device: str = "cpu",
        bits: int = 8,
        size: int = 768,
    ) -> None:
        dev.check_wish(device)
        if size not in SIZES:
            raise ConfigError(f"gemma: size must be one of {list(SIZES)}, not {size!r}")
        if bits not in (32, 8):
            raise ConfigError(f"gemma: bits must be 32 or 8, not {bits!r}")
        try:
            import onnxruntime as ort
            from tokenizers import AddedToken, Tokenizer
        except ImportError as exc:
            raise ConfigError(
                "gemma embedder needs the optional extra: pip install -e '.[embed]'"
            ) from exc
        root = _model_dir(model_dir, bits)
        _check_bits(root, bits)
        cfg = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        tok.enable_truncation(max_length=int(cfg.get("model_max_length", 2048)))
        special = json.loads((root / "special_tokens_map.json").read_text(encoding="utf-8"))
        for value in special.values():
            for t in value if isinstance(value, list) else [value]:
                tok.add_special_tokens([AddedToken(**t) if isinstance(t, dict) else t])
        pad = special["pad_token"]
        pad = pad["content"] if isinstance(pad, dict) else pad
        tok.enable_padding(direction="right", pad_id=tok.token_to_id(pad), pad_token=pad)
        self._tok, self._bits = tok, bits

        self._ort, self._file, self._threads = ort, _onnx_file(root), threads
        try:
            sess = dev.cpu_session(ort, self._file, threads)
        except Exception as exc:
            if bits == 32:
                raise
            raise ConfigError(
                f"gemma {bits} bit: onnxruntime could not load {self._file} (a newer onnxruntime "
                f"may be needed): {exc}"
            ) from exc
        self._inputs = {i.name for i in sess.get_inputs()}
        self._backend = (sess, "cpu")  # replaced as a whole: a running call keeps its own
        self.batch_size = batch_size
        self.dim = min(size, int(self._run(["dim probe"]).shape[1]))
        precision = "" if bits == 32 else f"-q{int(bits)}"
        self.embedder_id = f"embeddinggemma-300m@{REVISION[:7]}{precision}:{self.dim}"
        self.set_device(device)

    @property
    def device(self) -> str:
        return self._backend[1]

    def prepare_device(self, wish: str) -> tuple | None:
        """The backend for `wish`, loaded and probed but not yet used; None when nothing changes."""
        kind = dev.kind_for(self._ort, wish, self._bits)
        sess, now = self._backend
        if kind == now:
            return None
        if kind == "cpu":
            return dev.cpu_session(self._ort, self._file, self._threads), "cpu"
        try:
            probe = self._feed([PROBE])
            ref = np.asarray(sess.run(None, probe)[1], dtype=np.float32)[0]
            if kind == "mlx":
                gpu = dev.mlx_session(self._file, probe, ref)
            else:
                gpu = dev.cuda_session(self._ort, self._file, self._threads, probe, ref)
            if wish == "auto" and kind == "cuda":  # one question and a few messages: the faster device wins
                race = [probe, self._feed([PROBE] * 4)]
                if dev.seconds(gpu, race) >= dev.seconds(sess, race):
                    return None
            return gpu, kind
        except Exception as exc:  # any provider error: the CPU session stays
            warnings.warn(f"embedding on {kind} failed ({exc}), using the CPU", stacklevel=2)
            return None

    def use_device(self, backend: tuple | None) -> None:
        if backend is None:
            return
        was = self._backend[1]
        self._backend = backend
        if was == "mlx":
            mlx_gemma.release_cache()  # the old session is gone unless a call still runs on it

    def set_device(self, wish: str) -> None:
        self.use_device(self.prepare_device(wish))

    def _feed(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
        enc = self._tok.encode_batch(list(texts))
        feed = {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
        }
        return {k: v for k, v in feed.items() if k in self._inputs}

    def _run(self, texts: Sequence[str]) -> np.ndarray:
        feed = self._feed(texts)
        sess, kind = self._backend
        if kind == "cpu":
            return np.asarray(sess.run(None, feed)[1], dtype=np.float32)
        try:
            out = np.asarray(sess.run(None, feed)[1], dtype=np.float32)
            if not np.isfinite(out).all():
                raise RuntimeError("non-finite output")
            return out
        except Exception as exc:  # e.g. out of GPU memory: stay on the CPU from here on
            warnings.warn(f"embedding on {kind} failed ({exc}), using the CPU", stacklevel=2)
            self._backend = (dev.cpu_session(self._ort, self._file, self._threads), "cpu")
            return self._run(texts)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        # batch texts of similar length together: less padding, same vectors
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for s in range(0, len(order), self.batch_size):
            idx = order[s : s + self.batch_size]
            out[idx] = self._run([texts[i] for i in idx])[:, : self.dim]
        return shorten(out, self.dim)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Memories (documents): what the store holds."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._encode([DOC_PREFIX + t for t in texts])

    def embed_query(self, texts: Sequence[str]) -> np.ndarray:
        """Search text (task, steps, tool queries)."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._encode([QUERY_PREFIX + t for t in texts])
