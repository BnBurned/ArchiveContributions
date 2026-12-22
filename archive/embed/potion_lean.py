"""Lean loader for the potion (model2vec) models: the embedding table is memory-mapped.

The model2vec library reads the whole safetensors table into memory and converts it while loading.
Here the table stays in the file and the operating system pages in the rows that are used; the
tokenizer is the same `tokenizers` tokenizer.

Same vectors as the library, bit for bit (same float32 arithmetic): the text is cut to
`max_length * median token length` characters, tokenised, cut to `max_length` (512) tokens, unknown
tokens dropped, the table rows are added one after the other and divided by their number, and the
mean is normalised (sum of squares in 16 float32 lanes) when config.json says so. It is only used for the layout it
was checked against: ONE tensor "embeddings", 2-D, float32, a dimension that is a multiple of 16, rows contiguous in the file, no
"weights", no "mapping" tensors, config.json readable. For anything else `load` raises
`LayoutUnexpected` and the caller falls back to the library (with a notice).
"""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Sequence
from pathlib import Path

import numpy as np

MAX_LENGTH = 512  # model2vec's default token limit of `encode`
HEADER_LIMIT = 64 * 1024 * 1024  # a safetensors header larger than this is not a header


class LayoutUnexpected(ValueError):
    """The model files are not in the layout the lean loader was checked against."""


def read_header(path: str | os.PathLike[str]) -> tuple[dict, int, int]:
    """(header, data start, file size) of a safetensors file, validated: the header length fits the
    file, every tensor has dtype, shape and offsets, and the offsets stay inside the data."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise LayoutUnexpected("safetensors: file too short")
        (n,) = struct.unpack("<Q", raw)
        if n <= 0 or n > HEADER_LIMIT or 8 + n > size:
            raise LayoutUnexpected(f"safetensors: header length {n} does not fit the file ({size} bytes)")
        try:
            header = json.loads(f.read(n))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LayoutUnexpected("safetensors: header is not JSON") from exc
    if not isinstance(header, dict):
        raise LayoutUnexpected("safetensors: header is not an object")
    start = 8 + n
    for name, t in header.items():
        if name == "__metadata__":
            continue
        try:
            dtype, shape, (a, b) = t["dtype"], t["shape"], t["data_offsets"]
        except (TypeError, KeyError, ValueError) as exc:
            raise LayoutUnexpected(f"safetensors: tensor {name!r} lacks dtype, shape or offsets") from exc
        if not (isinstance(dtype, str) and isinstance(shape, list) and all(isinstance(x, int) and x >= 0 for x in shape)):
            raise LayoutUnexpected(f"safetensors: tensor {name!r} has a malformed entry")
        if not (isinstance(a, int) and isinstance(b, int) and 0 <= a <= b and start + b <= size):
            raise LayoutUnexpected(f"safetensors: tensor {name!r} offsets {a}-{b} lie outside the file")
    return header, start, size


class LeanStaticModel:
    """What Model2VecEmbedder needs of a model: `dim` and `encode`."""

    def __init__(self, table: np.ndarray, tokenizer, normalize: bool, unk_id: int | None,
                 max_length: int | None, median_len: int = 0):
        self.embedding = table
        self.dim = int(table.shape[1])
        self._tok = tokenizer
        self.normalize = normalize
        self._unk = unk_id
        self.max_length = max_length
        self._chars = max_length * median_len if max_length and median_len else None

    @classmethod
    def load(cls, directory: str | os.PathLike[str]) -> LeanStaticModel:
        d = Path(directory)
        st, cfg_path, tok_path = d / "model.safetensors", d / "config.json", d / "tokenizer.json"
        for p in (st, cfg_path, tok_path):
            if not p.is_file():
                raise LayoutUnexpected(f"missing file {p}")
        header, start, _ = read_header(st)
        names = [k for k in header if k != "__metadata__"]
        if names != ["embeddings"]:
            raise LayoutUnexpected(f"tensors {sorted(names)} (expected only 'embeddings'; weights or mapping tensors need the library)")
        t = header["embeddings"]
        if t["dtype"] != "F32" or len(t["shape"]) != 2 or t["shape"][0] <= 0 or t["shape"][1] <= 0:
            raise LayoutUnexpected(f"embeddings: dtype {t['dtype']}, shape {t['shape']} (expected 2-D float32)")
        rows, dim = t["shape"]
        if dim % LANES:
            raise LayoutUnexpected(f"embedding dimension {dim} is not a multiple of {LANES}")
        a, b = t["data_offsets"]
        if b - a != rows * dim * 4:
            raise LayoutUnexpected("embeddings: byte range does not match rows x dim x 4")
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LayoutUnexpected("config.json is not readable JSON") from exc
        if not isinstance(cfg, dict) or not isinstance(cfg.get("normalize", False), bool):
            raise LayoutUnexpected("config.json: unexpected 'normalize'")
        if cfg.get("max_length", MAX_LENGTH) != MAX_LENGTH:
            raise LayoutUnexpected(f"config.json: max_length {cfg.get('max_length')!r} (expected {MAX_LENGTH})")
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_path))
        tok.no_truncation()
        tok.no_padding()
        if tok.get_vocab_size() != rows:
            raise LayoutUnexpected(f"tokenizer has {tok.get_vocab_size()} tokens, table {rows} rows")
        table = np.memmap(st, dtype="<f4", mode="r", offset=start + a, shape=(rows, dim))
        unk = _unk_id(tok_path, tok)
        median = int(np.median([len(t) for t in tok.get_vocab()]))
        return cls(table, tok, bool(cfg.get("normalize", False)), unk, MAX_LENGTH, median)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        counted: list[int] = []
        if self._chars:
            texts = [t[: self._chars] for t in texts]
        for i, enc in enumerate(self._tok.encode_batch(list(texts), add_special_tokens=False)):
            ids = enc.ids
            if self.max_length:
                ids = ids[: self.max_length]
            if self._unk is not None:
                ids = [x for x in ids if x != self._unk]
            if not ids:
                continue
            out[i] = self.embedding[ids].mean(axis=0)
            counted.append(i)
        if self.normalize and counted:
            out[counted] = _unit_rows(out[counted])
        return out


LANES = 16


def _unit_rows(v: np.ndarray) -> np.ndarray:
    """Rows divided by their L2 norm with the library's arithmetic: the sum of squares is kept in
    16 float32 lanes (element j goes to lane j mod 16), the lanes are added one after the other,
    the norm is the float32 square root, and each element is divided by it."""
    b, dim = v.shape
    q = (v * v).reshape(b, dim // LANES, LANES)
    lanes = np.zeros((b, LANES), dtype=np.float32)
    for k in range(dim // LANES):
        lanes = lanes + q[:, k, :]
    total = np.zeros(b, dtype=np.float32)
    for j in range(LANES):
        total = total + lanes[:, j]
    norm = np.sqrt(total)
    norm = np.where(norm > 0, norm, np.float32(1.0)).astype(np.float32)
    return (v / norm[:, None]).astype(np.float32)


def _unk_id(tok_path: Path, tok) -> int | None:
    try:
        model = json.loads(tok_path.read_text(encoding="utf-8")).get("model", {})
        unk = model.get("unk_id")
        if unk is None and isinstance(model.get("unk_token"), str):
            unk = tok.token_to_id(model["unk_token"])
        return None if unk is None else int(unk)
    except (OSError, ValueError):
        return None
