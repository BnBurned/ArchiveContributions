"""Shorter gemma vectors without the model: a stored vector is cut and normalised. The stores do it
for searching (`vector_by_window`), `reindex` for a new file.

Reindex cuts only when both embedders are the same model at the same precision (their ids differ in the size
alone) and the texts that are embedded do not change (same context_index and split_long_turns).
Anything without a usable stored vector is left to the embedder."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any

import numpy as np

SEARCH_SIZES = (128, 768)  # the lengths a search may use

SAME_TEXT = ("context_index", "split_long_turns")


def shorten(vecs: np.ndarray, size: int) -> np.ndarray:
    """The first `size` numbers of each row, L2-normalised again (float32)."""
    out = np.array(vecs[..., :size], dtype=np.float32)
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


# ------------------------------------------------------- vector_by_window
def border(value: Any) -> int:
    """A window size: a whole number of tokens, or text such as "6144" or "6k" (1k = 1024)."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    m = re.fullmatch(r"\s*([0-9]+)\s*([kK]?)\s*", value) if isinstance(value, str) else None
    if m is None:
        raise ValueError(f"a window border is 0 or more tokens (6144 or \"6k\"), not {value!r}")
    return int(m[1]) * (1024 if m[2] else 1)


def _label(tokens: int) -> str:
    return f"{tokens // 1024}k" if tokens and tokens % 1024 == 0 else str(tokens)


def parse_steps(value: Any) -> dict[str, int]:
    """The canonical table {"from this window on": numbers searched with} of `value`: a table, the
    text "0:768, 6k:256", or one number for every window. ValueError with what is wrong."""
    if isinstance(value, str) and re.fullmatch(r"\s*[0-9]+\s*", value):
        value = int(value)
    if isinstance(value, int) and not isinstance(value, bool):
        pairs = [(0, value)]
    elif isinstance(value, str):
        pairs = []
        for item in (x for x in value.split(",") if x.strip()):
            left, sep, right = item.partition(":")
            if not sep or not re.fullmatch(r"\s*[0-9]+\s*", right):
                raise ValueError(f"expected \"window:numbers\" steps such as \"0:768, 6k:256\", got {item.strip()!r}")
            pairs.append((left, int(right)))
    elif isinstance(value, dict):
        pairs = list(value.items())
    else:
        raise ValueError(f"expected a table such as {{\"0\" = 768, \"6k\" = 256}} or one number, got {value!r}")
    if not pairs:
        raise ValueError("no steps; give at least the one from window 0")
    steps: dict[int, int] = {}
    for key, size in pairs:
        at = border(key)
        if at in steps:
            raise ValueError(f"two steps for the border {_label(at)}")
        lo, hi = SEARCH_SIZES
        if not isinstance(size, int) or isinstance(size, bool) or not lo <= size <= hi:
            raise ValueError(f"the numbers searched with are a whole number from {lo} to {hi}, not {size!r}")
        steps[at] = size
    if 0 not in steps:
        raise ValueError(f"no step from window 0: say what windows below {_label(min(steps))} use, "
                         f"for example \"0\" = 768")
    return {_label(at): steps[at] for at in sorted(steps)}


def size_at(steps: dict[str, int], window: int) -> int:
    """The step of a canonical table that `window` falls in."""
    return max((border(k), v) for k, v in steps.items() if border(k) <= window)[1]


def level(measured: dict[int, float], size: int, *, up: bool = False) -> float:
    """A score level for `size`: the measured one, or one between the two nearest measured sizes,
    on the careful side. Cosines rise roughly with 1/size, so the level is interpolated along that
    (below the straight line: less is flagged or left out); `up` takes the straight line in size
    and rounds up."""
    at = sorted(measured, reverse=not up)
    x = (lambda n: n) if up else (lambda n: 1.0 / n)
    value = float(np.interp(x(size), [x(n) for n in at], [measured[n] for n in at])) * 1000
    return (math.ceil(value - 1e-6) if up else math.floor(value + 1e-6)) / 1000


def applies(old_id: str, new_id: str, old: dict[str, Any], new: dict[str, Any]) -> bool:
    """`old_id`, `new_id`: embedder ids; `old`, `new`: settings holding SAME_TEXT."""
    head, _, size = old_id.rpartition(":")
    new_head, _, new_size = new_id.rpartition(":")
    return (head == new_head and head.startswith("embeddinggemma") and int(new_size) < int(size)
            and all(old.get(k) == new.get(k) for k in SAME_TEXT))


def node_cache(dst, row: dict[str, Any], lookup) -> dict[str, Any]:
    """{embedded text: shortened vector} for the nodes of one stored session, as `dst` will build
    them. `lookup(node id)` -> (label, text, stored vector) or None. A stored node with another
    label or text than the one being built is not used."""
    specs = dst._specs(row["sid"], row["date"], row["turns"], row["nums"])
    nodes = [(sp.node, sp.embed) for sp in specs]
    sess = dst._session_node(row["sid"], row["date"])
    nodes.append((sess, sess.embed_text()))
    size = dst.system.embedder.dim
    out = {}
    for node, text in nodes:
        have = lookup(node.id)
        if have is not None and have[:2] == (node.label, node.text) and len(have[2]) >= size:
            out[text] = shorten(have[2], size)
    return out
