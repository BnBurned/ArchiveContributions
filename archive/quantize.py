"""Build the 8 bit EmbeddingGemma folder from the local 32-bit export.

    python -m archive.models quantize gemma      (or: quantize gemma 8)

Needs the optional package `onnx` (extra `quantize`), only here: the built folder is self-contained
and is read with onnxruntime alone. Same input, same output bytes. The folder is built under a
temporary name, compared with the 32-bit model and renamed, so it is either complete or absent.

MatMul weights go into MatMulNBits (8 bit, blocks of 32, asymmetric, accuracy_level 4); the
embedding table is stored as int8 with one scale per row.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

import numpy as np

from archive import modelhome as mh
from archive.embed import gemma as G
from archive.errors import ConfigError

BITS = 8
NAME = f"gemma-{BITS}"
MIN_COSINE = 0.99  # against the 32-bit model, on PROBES
BLOCK = 32
TABLE = "model.embed_tokens.weight"
PROBES = (
    "The meeting moved to Tuesday at ten.",
    "Ada adopted a grey cat called Miso and takes it to the vet next week.",
    "Toplantı salıya alındı, raporu cuma gününe kadar göndermem gerekiyor.",
    "What did Can say about the marathon training plan?",
    "Invoice 4471: 3 items, total 129.90 EUR, due 2026-03-14.",
    "def add(a, b):\n    return a + b",
    "ok",
    "We talked for a long time about the trip: the night train, the hostel near the harbour, "
    "the museum that was closed on Monday and the bakery with the rye bread. " * 4,
)


def _onnx():
    try:
        import onnx
    except ImportError as exc:
        raise ConfigError(
            "quantize needs the package 'onnx': pip install onnx (or pip install -e '.[quantize]')"
        ) from exc
    return onnx


def _quantizer():
    try:
        from onnxruntime.capi._pybind_state import quantize_matmul_8bits
    except ImportError as exc:
        raise ConfigError("quantize needs a newer onnxruntime: pip install -U onnxruntime") from exc
    return quantize_matmul_8bits


def _load(onnx, src: Path):
    """The model with every external tensor read in. Reads through symlinks (the Hugging Face
    cache), which onnx's own loader refuses."""
    model = onnx.load(str(src), load_external_data=False)
    maps: dict[str, np.memmap] = {}
    for t in model.graph.initializer:
        if t.data_location != onnx.TensorProto.EXTERNAL:
            continue
        info = {e.key: e.value for e in t.external_data}
        name = info["location"]
        if name not in maps:
            maps[name] = np.memmap((src.parent / name).resolve(), np.uint8, "r")
        start = int(info.get("offset", 0))
        t.raw_data = maps[name][start : start + int(info["length"])].tobytes()
        del t.external_data[:]
        t.data_location = onnx.TensorProto.DEFAULT
    return model


class _Graph:
    def __init__(self, onnx, model) -> None:
        self.h, self.nh, self.T = onnx.helper, onnx.numpy_helper, onnx.TensorProto
        self.g = model.graph
        self.inits = {i.name: i for i in self.g.initializer}

    def array(self, name: str) -> np.ndarray:
        return self.nh.to_array(self.inits[name])

    def drop(self, name: str) -> None:
        self.g.initializer.remove(self.inits.pop(name))

    def add(self, name: str, a: np.ndarray) -> None:
        self.g.initializer.append(self.nh.from_array(a, name))

    def matmuls(self) -> None:
        """Every MatMul with a constant weight becomes a MatMulNBits."""
        quantize = _quantizer()
        new = []
        for n in self.g.node:
            if n.op_type != "MatMul" or n.input[1] not in self.inits:
                new.append(n)
                continue
            w = n.input[1]
            a = self.array(w).astype(np.float32)
            k, out = a.shape
            blocks = (k + BLOCK - 1) // BLOCK
            if blocks * BLOCK > k:
                a = np.pad(a, ((0, blocks * BLOCK - k), (0, 0)))
            a = np.ascontiguousarray(a)
            q = np.zeros((out, blocks, BLOCK), np.uint8)
            zero = np.zeros((out, blocks), np.uint8)
            scale = np.zeros((out, blocks), np.float32)
            quantize(q, a, scale, zero, BLOCK, out, k, False)
            self.drop(w)
            self.add(w + "_q", q)
            self.add(w + "_s", scale)
            self.add(w + "_z", zero)
            new.append(self.h.make_node(
                "MatMulNBits", [n.input[0], w + "_q", w + "_s", w + "_z"], list(n.output),
                name=n.name, domain="com.microsoft", K=k, N=out, bits=BITS, block_size=BLOCK,
                accuracy_level=4))
        del self.g.node[:]
        self.g.node.extend(new)

    def table(self) -> None:
        """The Gather of the embedding table reads an int8 table and one scale per row."""
        node = next((x for x in self.g.node if x.op_type == "Gather" and x.input[0] == TABLE), None)
        if node is None:
            raise ConfigError(f"quantize: not the expected model (no Gather of {TABLE})")
        at = list(self.g.node).index(node)
        w, ids, out = node.input[0], node.input[1], node.output[0]
        a = self.array(w)
        make = self.h.make_node
        self.drop(w)
        scale = np.abs(a).max(1, keepdims=True) / 127
        scale[scale == 0] = 1
        self.add(w + "_q", np.rint(a / scale).astype(np.int8))
        self.add(w + "_s", scale.astype(np.float32))
        nodes = [make("Gather", [w + "_q", ids], ["e_q"]), make("Cast", ["e_q"], ["e_f"], to=self.T.FLOAT),
                 make("Gather", [w + "_s", ids], ["e_s"]), make("Mul", ["e_f", "e_s"], [out])]
        self.g.node.remove(node)
        for j, x in enumerate(nodes):
            self.g.node.insert(at + j, x)


def convert(src: Path, dest: Path) -> None:
    """Write the 8 bit version of the graph file `src` to `dest` (and `dest` + "_data")."""
    onnx = _onnx()
    model = _load(onnx, src)
    graph = _Graph(onnx, model)
    graph.matmuls()
    graph.table()
    onnx.save_model(model, str(dest), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=dest.name + "_data", size_threshold=1024)


LICENSES = Path(__file__).with_name("licenses")

def _notice() -> str:
    return (
        f"MODIFIED MODEL: the weights of EmbeddingGemma-300m in this folder were modified "
        f"(converted to {BITS} bit by the Archive project).\n\n"
        f"Derived from: {G.REPO}, revision {G.REVISION}\n"
        "Changed: MatMul weights quantized to 8 bit (blocks of 32), embedding table to 8 bit. "
        "The tokenizer and configuration files are unchanged.\n\n"
        "Gemma is provided under and subject to the Gemma Terms of Use found at "
        "gemma.ai/resources/terms\n\n"
        "Use of this model is subject to the use restrictions in Section 3.2 of those terms and "
        "to the policy at gemma.ai/resources/prohibited-use/\n"
    )


def _vectors(emb) -> np.ndarray:
    return np.concatenate([emb.embed(PROBES), emb.embed_query(PROBES)])


def check(ref: np.ndarray, folder: Path) -> float:
    """Lowest cosine of the built folder against the 32-bit vectors `ref`; ConfigError if bad."""
    out = _vectors(G.GemmaEmbedder(folder, bits=BITS))
    if out.shape != ref.shape or not np.isfinite(out).all():
        raise ConfigError(f"{NAME}: the converted model gives unusable vectors")
    low = float((out * ref).sum(1).min())  # both are normalised
    if not low >= MIN_COSINE:
        raise ConfigError(
            f"{NAME}: the converted model differs too much from the 32-bit model "
            f"(cosine {low:.4f}, need {MIN_COSINE}); nothing was written")
    return low


def _exists(target: Path) -> ConfigError:
    return ConfigError(f"{NAME}: {target} already exists; use --force to overwrite")


def _build(source: Path, ref: np.ndarray, target: Path, force: bool) -> float:
    tmp = target.with_name(f".{target.name}.tmp-{uuid.uuid4().hex[:8]}")
    old = tmp.with_name(tmp.name + ".old")
    try:
        (tmp / "onnx").mkdir(parents=True)
        for f in G.FILES:
            if not f.startswith("onnx/"):
                shutil.copyfile(source / f, tmp / f)
        convert(G._onnx_file(source), G._onnx_file(tmp))
        (tmp / "NOTICE.txt").write_text(_notice(), encoding="utf-8", newline="\n")
        for name in mh.LICENSE_FILES:  # the full texts travel with the weights
            shutil.copyfile(LICENSES / name, tmp / name)
        marker = {"bits": BITS, "source": G.REPO, "revision": G.REVISION}
        (tmp / mh.MARKER).write_text(json.dumps(marker) + "\n", encoding="utf-8", newline="\n")
        for p in tmp.rglob("*"):
            if p.is_file():
                p.chmod(0o644)  # onnx writes the data file private; these folders are shipped
        low = check(ref, tmp)
        if os.path.lexists(target):
            if not force:
                raise _exists(target)
            os.rename(target, old)
        os.rename(tmp, target)
        return low
    finally:
        _delete(tmp)
        if os.path.lexists(old):
            if os.path.lexists(target):
                _delete(old)
            else:  # the new folder did not get there: the previous one goes back
                os.rename(old, target)


def _delete(p: Path) -> None:
    if p.is_dir() and not p.is_symlink():
        shutil.rmtree(p, ignore_errors=True)
    elif os.path.lexists(p):
        p.unlink()


def quantize(*, force: bool = False, out=print) -> Path:
    """Build gemma-8 in the models directory. Returns the folder."""
    _onnx()
    root = mh.models_dir()
    target = root / NAME
    if os.path.lexists(target) and not force:
        raise _exists(target)
    source = G._model_dir(None, 32)
    try:
        root.mkdir(parents=True, exist_ok=True)
        ref = _vectors(G.GemmaEmbedder(source, bits=32))
        low = _build(source, ref, target, force)
        size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
        out(f"{NAME}: {target}  {size / 1e6:.0f} MB  (cosine >= {low:.4f} vs 32 bit)")
    except OSError as exc:
        raise ConfigError(f"quantize: {exc}") from exc
    return target
