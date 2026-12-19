"""EmbeddingGemma-300m on CPU through ONNX Runtime (ADR-0017).

Archive's default embedder since v6. Multilingual (R10), 768 dimensions, separate
prompts for memories (documents) and queries, as on the model card:

    memory  "title: none | text: <text>"          -> embed()
    query   "task: search result | query: <text>"  -> embed_query()

Limbo and `ltm_search` call `embed_query` for the text they search with when an
embedder has it; stored vectors always come from `embed`. The ONNX export
(onnx-community/embeddinggemma-300m-ONNX, pinned revision) includes the pooling and
projection layers; its second output is the sentence embedding.

Dependencies: onnxruntime, tokenizers, huggingface_hub (extra `embed`), all with
win-arm64 wheels (checked 2026-12-08). Not fastembed: one of its dependencies
(py-rust-stemmers) has no win-arm64 wheel. Vectors match fastembed's to float noise.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from archive.errors import ConfigError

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


def _model_dir(model_dir: str | os.PathLike | None) -> Path:
    if model_dir is not None:
        return Path(model_dir)
    from archive import modelhome as mh  # explicit env dir, models directory, local HF cache; never the network

    found = mh.local_dir("gemma", FILES) or mh.hf_cache_dir("gemma", FILES)
    if found is None:
        raise mh.missing("gemma", "embedder")
    return found


class GemmaEmbedder:
    """`get_embedder("gemma")`. `model_dir`: a local copy of the ONNX export (else the models
    directory or the local Hugging Face cache, pinned revision; a missing model raises ConfigError
    naming `python -m archive.models download gemma`; nothing is ever fetched while opening)."""

    def __init__(
        self,
        model_dir: str | os.PathLike | None = None,
        *,
        batch_size: int = 16,
        threads: int | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
            from tokenizers import AddedToken, Tokenizer
        except ImportError as exc:
            raise ConfigError(
                "gemma embedder needs the optional extra: pip install -e '.[embed]'"
            ) from exc
        root = _model_dir(model_dir)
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
        self._tok = tok

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self._sess = ort.InferenceSession(
            str(root / "onnx" / "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self._sess.get_inputs()}
        self.batch_size = batch_size
        self.dim = int(self._run(["dim probe"]).shape[1])
        self.embedder_id = f"embeddinggemma-300m@{REVISION[:7]}:{self.dim}"

    def _run(self, texts: Sequence[str]) -> np.ndarray:
        enc = self._tok.encode_batch(list(texts))
        feed = {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
        }
        feed = {k: v for k, v in feed.items() if k in self._inputs}
        return np.asarray(self._sess.run(None, feed)[1], dtype=np.float32)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        # batch texts of similar length together: less padding, same vectors
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for s in range(0, len(order), self.batch_size):
            idx = order[s : s + self.batch_size]
            out[idx] = self._run([texts[i] for i in idx])
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms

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
