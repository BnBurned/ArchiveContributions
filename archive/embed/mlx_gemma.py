"""EmbeddingGemma on the Apple GPU through MLX (`device="mlx"`, extra `mlx`).

The network is rebuilt here from the ONNX export and takes its weights from the same files the
CPU reads: MatMulNBits weights (8 bit, blocks of 32) are MLX's own affine quantization with group
size 32, so they are used as they are. Everything is computed in float32: float16 overflows and
bfloat16 moves the vectors further from the CPU's without being faster. As in the export, every layer attends to the whole text in
both directions (no sliding window); only the RoPE tables differ between layers.

`Session` answers like the ONNX session in archive/embed/gemma.py. All MLX work of the process
runs on one thread: MLX streams and compiled functions belong to the thread that made them.
"""

from __future__ import annotations

import platform
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# padded lengths: few shapes, so compiled graphs are reused
LENGTHS = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048)
MAX_ROWS = 16
MAX_TOKENS = 4096  # rows x padded length of one GPU batch
CACHE_LIMIT = 256 * 2**20  # bytes of freed GPU buffers MLX may keep (process wide)
HEADS, HEAD_DIM, GROUP = 3, 256, 32
EPS = 1e-6

_worker: ThreadPoolExecutor | None = None
_lock = threading.Lock()
_networks: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def unavailable() -> str | None:
    """Why MLX cannot be used here, or None."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return "this is not an Apple silicon Mac"
    try:
        import mlx.core as mx
        import onnx  # noqa: F401  (reads the weights)
    except Exception as exc:  # a broken install may raise more than ImportError
        return f"{exc}; pip install -e '.[mlx]'"
    if not mx.metal.is_available():
        return "Metal is not available"
    return None


def _on_worker(fn, *args):
    global _worker
    with _lock:
        if _worker is None:
            _worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="archive-mlx")
    return _worker.submit(fn, *args).result()


def _initializers(path: Path) -> dict[str, np.ndarray]:
    """Weights of the graph file by name; external ones are memory-mapped, not read."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    maps: dict[str, np.memmap] = {}
    out = {}
    for t in model.graph.initializer:
        if t.data_location != onnx.TensorProto.EXTERNAL:
            if not t.name.startswith("/"):  # graph constants are not weights
                out[t.name] = onnx.numpy_helper.to_array(t)
            continue
        info = {e.key: e.value for e in t.external_data}
        name = info["location"]
        if name not in maps:  # resolve(): the Hugging Face cache holds symlinks
            maps[name] = np.memmap((path.parent / name).resolve(), np.uint8, "r")
        start = int(info.get("offset", 0))
        out[t.name] = np.ndarray(
            tuple(t.dims), onnx.helper.tensor_dtype_to_np_dtype(t.data_type),
            buffer=maps[name], offset=start)
    return out


class Network:
    """The weights on the GPU and the compiled forward pass. Built and called on the worker."""

    def __init__(self, path: Path) -> None:
        import mlx.core as mx
        from mlx import nn

        mx.set_cache_limit(CACHE_LIMIT)
        w = _initializers(path)
        self.quantized = "model.embed_tokens.weight_q" in w
        def plain(name):
            return mx.array(np.ascontiguousarray(w[name]))

        def linear(name):
            if not self.quantized:
                m = mx.array(np.ascontiguousarray(w[name + ".weight"]))  # stored as [in, out]
                return lambda x: x @ m
            q, s, z = (w[f"{name}.weight_{c}"] for c in "qsz")
            packed = mx.array(np.ascontiguousarray(q).reshape(len(q), -1).view(np.uint32))
            scales = mx.array(np.ascontiguousarray(s))
            biases = -mx.array(np.ascontiguousarray(z)).astype(mx.float32) * scales
            mx.eval(packed, scales, biases)
            return lambda x: mx.quantized_matmul(x, packed, scales, biases, group_size=GROUP, bits=8)

        def norm(name):
            weight = plain(name + ".weight")
            mx.eval(weight)
            return lambda x: mx.fast.rms_norm(x, weight, EPS)

        layers = []
        for i in range(24):
            p = f"model.layers.{i}."
            kind = "global" if i % 6 == 5 else "local"
            layers.append((
                norm(p + "input_layernorm"),
                *(linear(p + f"attn.{n}_proj.MatMul") for n in "qkvo"),
                norm(p + "attn.q_norm.layernorm"), norm(p + "attn.k_norm.layernorm"),
                norm(p + "post_attention_layernorm"), norm(p + "pre_feedforward_layernorm"),
                *(linear(p + f"mlp.{n}_proj.MatMul") for n in ("gate", "up", "down")),
                norm(p + "post_feedforward_layernorm"), kind,
            ))
        final = norm("model.layers.24.final_norm_layernorm")
        dense = [linear(f"/model/st/dense_{i}") for i in (1, 2)]
        tables = {k: (plain(f"cos_cache_{k}"), plain(f"sin_cache_{k}")) for k in ("local", "global")}
        mx.eval(*(a for pair in tables.values() for a in pair))
        scale = mx.array(768**0.5, dtype=mx.float32)

        # the embedding table stays in the mapped file; only the looked up rows go to the GPU
        if self.quantized:
            table, row_scale = w["model.embed_tokens.weight_q"], w["model.embed_tokens.weight_s"]
            self.lookup = lambda ids: table[ids].astype(np.float32) * row_scale[ids]
        else:
            table = w["model.embed_tokens.weight"]
            self.lookup = lambda ids: np.asarray(table[ids])

        def rotate(x, cos, sin):
            a, b = x[..., : HEAD_DIM // 2], x[..., HEAD_DIM // 2 :]
            return mx.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)

        def forward(x, mask):
            rows, length = x.shape[0], x.shape[1]
            x = x * scale
            keep = mask[:, None, None, :].astype(mx.bool_)
            pos = {k: (c[:length], s[:length]) for k, (c, s) in tables.items()}
            for (n_in, q_p, k_p, v_p, o_p, q_n, k_n, n_att, n_ff, gate, up, down, n_out, kind) in layers:
                cos, sin = pos[kind]
                h = n_in(x)
                q = q_n(q_p(h).reshape(rows, length, HEADS, HEAD_DIM)).transpose(0, 2, 1, 3)
                k = k_n(k_p(h).reshape(rows, length, 1, HEAD_DIM)).transpose(0, 2, 1, 3)
                v = v_p(h).reshape(rows, length, 1, HEAD_DIM).transpose(0, 2, 1, 3)
                a = mx.fast.scaled_dot_product_attention(
                    rotate(q, cos, sin), rotate(k, cos, sin), v,
                    scale=HEAD_DIM**-0.5, mask=keep)
                x = x + n_att(o_p(a.transpose(0, 2, 1, 3).reshape(rows, length, -1)))
                h = n_ff(x)
                x = x + n_out(down(nn.gelu_approx(gate(h)) * up(h)))
            h = final(x)
            m = mask[:, :, None].astype(mx.float32)
            pooled = (h * m).sum(1) / mx.maximum(m.sum(1), 1e-9)
            out = dense[1](dense[0](pooled))
            return out / mx.sqrt((out * out).sum(-1, keepdims=True) + 1e-6)

        self.forward = mx.compile(forward)

    def run(self, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Sentence embeddings of right-padded token rows, batched by length."""
        import mlx.core as mx

        used = mask.sum(1)
        order = np.argsort(used, kind="stable")
        out = np.empty((len(ids), 768), dtype=np.float32)
        at = 0
        while at < len(order):
            end, width = at + 1, _bucket(used[order[at]])
            while end < len(order) and end - at < MAX_ROWS:
                wider = _bucket(used[order[end]])
                if (end - at + 1) * wider > MAX_TOKENS:
                    break
                end, width = end + 1, wider
            idx = order[at:end]
            rows = 1 << (len(idx) - 1).bit_length()  # 1, 2, 4, 8 or 16
            tok = np.zeros((rows, width), dtype=np.int64)
            keep = np.zeros((rows, width), dtype=np.int32)
            n = min(width, ids.shape[1])
            tok[: len(idx), :n] = ids[idx, :n]
            keep[: len(idx), :n] = mask[idx, :n]
            keep[len(idx) :, 0] = 1
            emb = self.forward(mx.array(self.lookup(tok)), mx.array(keep))
            mx.eval(emb)
            out[idx] = np.array(emb, copy=False)[: len(idx)]
            at = end
        return out


def _bucket(tokens: int) -> int:
    return next((n for n in LENGTHS if n >= tokens), int(tokens))


class Session:
    """The MLX stand-in for the ONNX session: `run(None, feed)[1]` is the sentence embedding."""

    def __init__(self, path: Path) -> None:
        self._net = _on_worker(_network, Path(path))

    def run(self, _outputs, feed: dict) -> list:
        ids, mask = feed["input_ids"], feed["attention_mask"]
        return [None, _on_worker(self._net.run, ids, mask)]

    def warm_up(self, lengths: tuple = (16, 24, 32, 48, 64, 96, 128)) -> None:
        """Compile the shapes of single questions ahead of the first call."""
        for n in lengths:
            ids = np.full((1, n), 2, dtype=np.int64)
            self.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})


def _network(path: Path) -> Network:
    key = str(path.resolve())
    net = _networks.get(key)
    if net is None:
        net = _networks[key] = Network(path)
    return net


def release_cache() -> None:
    """Give the cached GPU buffers back (after a session was dropped)."""
    if _worker is None:
        return
    import mlx.core as mx

    _on_worker(mx.clear_cache)
