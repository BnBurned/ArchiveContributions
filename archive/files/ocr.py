"""OCR processor: PaddleOCR (PP-OCR) detection v3 + latin recognition, ONNX, numpy and Pillow only.

    read_image(arr, lim, deadline) -> list[Line]       lines in reading order
    extract_image(path, lim, deadline) -> Extraction   one segment per picture

Pipeline: resize (multiples of 32) and normalise -> DB probability map -> threshold ->
connected components (run based, 8-neighbour) -> oriented rectangle of each component (principal
axes; axis-aligned when the blob is not elongated) -> score filter -> expand by
area * unclip_ratio / perimeter -> straighten the crop -> recognition (height 48, CTC) -> lines
sorted top to bottom, left to right. No OpenCV, no pyclipper.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from archive.errors import FileError
from archive.files import imaging, runtime
from archive.files.base import Deadline, Extraction, Segment, clean_line
from archive.files.limits import DEFAULT, Limits

DET_LIMIT_SIDE = 960
DET_MIN_SIDE = 640  # smaller pictures are enlarged to this long side (small print)
DET_THRESH = 0.3
BOX_THRESH = 0.6
UNCLIP_RATIO = 1.5
MIN_BOX_SIDE = 3.0
MIN_AREA = 12
REC_HEIGHT = 48
REC_MAX_WIDTH = 3200
REC_SCORE_MIN = 0.5
DET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
DET_STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class Line:
    text: str
    score: float
    cx: float
    cy: float
    h: float
    box: np.ndarray  # 4x2 in picture coordinates


# ------------------------------------------------------------- detection
def det_preprocess(img: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(1,3,H',W') float32 and the scale factors (x, y) from the picture to the network input."""
    h, w = img.shape[:2]
    scale = 1.0
    longest = max(h, w)
    if longest > DET_LIMIT_SIDE:
        scale = DET_LIMIT_SIDE / longest
    elif longest < DET_MIN_SIDE:
        scale = DET_MIN_SIDE / longest
    nh = max(32, int(round(h * scale / 32)) * 32)
    nw = max(32, int(round(w * scale / 32)) * 32)
    x = imaging.resize_rgb(img, nw, nh, "bilinear").astype(np.float32) / 255.0
    x = x[:, :, ::-1]  # the reference pipeline feeds BGR
    x = (x - DET_MEAN) / DET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), nw / w, nh / h


def label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected components of a boolean image by runs per row and union-find.
    Returns (labels, count); labels are 1..count, 0 is background."""
    h, w = mask.shape
    parent: list[int] = [0]

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    rows: list[list[tuple[int, int, int]]] = []
    prev: list[tuple[int, int, int]] = []
    for y in range(h):
        row = mask[y]
        d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        starts = np.nonzero(d == 1)[0]
        ends = np.nonzero(d == -1)[0]  # exclusive
        cur: list[tuple[int, int, int]] = []
        j = 0
        for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
            parent.append(len(parent))
            rid = len(parent) - 1
            while j < len(prev) and prev[j][1] < s:  # previous run ends left of s-1 (8-neighbour: e2 >= s)
                j += 1
            k = j
            while k < len(prev) and prev[k][0] <= e:
                ra, rb = find(rid), find(prev[k][2])
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
                k += 1
            cur.append((s, e, rid))
        rows.append(cur)
        prev = cur
    remap: dict[int, int] = {}
    lab = np.zeros((h, w), np.int32)
    for y, cur in enumerate(rows):
        for s, e, rid in cur:
            root = find(rid)
            lab[y, s:e] = remap.setdefault(root, len(remap) + 1)
    return lab, len(remap)


def oriented_rect(ys: np.ndarray, xs: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
    """(centre, long side, short side, long axis, short axis) of the oriented bounding rectangle
    of a pixel set; axis-aligned when the set is not elongated."""
    pts = np.stack([xs, ys], 1).astype(np.float64)
    c = pts.mean(0)
    q = pts - c
    cov = q.T @ q / max(1, len(q))
    vals, vecs = np.linalg.eigh(cov)
    u = vecs[:, 1]
    if math.sqrt(vals[1] / max(vals[0], 1e-9)) < 1.5:  # not elongated: axis-aligned
        u = np.array([1.0, 0.0])
    if u[0] < 0:
        u = -u
    v = np.array([-u[1], u[0]])
    pu, pv = q @ u, q @ v
    lo_u, hi_u, lo_v, hi_v = pu.min(), pu.max() + 1, pv.min(), pv.max() + 1
    centre = c + u * (lo_u + hi_u) / 2 + v * (lo_v + hi_v) / 2
    return centre, float(hi_u - lo_u), float(hi_v - lo_v), u, v


def det_boxes(prob: np.ndarray, sx: float, sy: float, *, max_boxes: int, thresh: float = DET_THRESH,
              box_thresh: float = BOX_THRESH, unclip: float = UNCLIP_RATIO) -> list[np.ndarray]:
    """Boxes (4x2, picture coordinates; upper left, upper right, lower right, lower left) from a DB
    probability map (H', W')."""
    mask = prob > thresh
    lab, n = label_components(mask)
    if n == 0:
        return []
    ys, xs = np.nonzero(lab)
    lv = lab[ys, xs]
    order = np.argsort(lv, kind="stable")
    ys, xs, lv = ys[order], xs[order], lv[order]
    cuts = np.nonzero(np.diff(lv))[0] + 1
    out: list[tuple[float, np.ndarray]] = []
    H, W = prob.shape
    for gy, gx in zip(np.split(ys, cuts), np.split(xs, cuts), strict=True):
        if len(gy) < MIN_AREA:
            continue
        centre, L, S, u, v = oriented_rect(gy, gx)
        if min(L, S) < MIN_BOX_SIDE:
            continue
        # score: mean probability over the oriented rectangle (like the reference "fast" mode)
        y0, y1 = max(0, int(gy.min()) - 1), min(H, int(gy.max()) + 2)
        x0, x1 = max(0, int(gx.min()) - 1), min(W, int(gx.max()) + 2)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.stack([xx.ravel() + 0.5 - centre[0], yy.ravel() + 0.5 - centre[1]], 1)
        inside = (np.abs(d @ u) <= L / 2) & (np.abs(d @ v) <= S / 2)
        score = float(prob[y0:y1, x0:x1].ravel()[inside].mean()) if inside.any() else 0.0
        if score < box_thresh:
            continue
        dist = L * S * unclip / (2.0 * (L + S))
        L2, S2 = L + 2 * dist, S + 2 * dist
        corners = np.array([centre - u * L2 / 2 - v * S2 / 2, centre + u * L2 / 2 - v * S2 / 2,
                            centre + u * L2 / 2 + v * S2 / 2, centre - u * L2 / 2 + v * S2 / 2])
        corners[:, 0] /= sx
        corners[:, 1] /= sy
        out.append((score, corners))
    out.sort(key=lambda t: -t[0])
    return [c for _, c in out[:max_boxes]]


def crop_box(img: np.ndarray, box: np.ndarray) -> np.ndarray:
    """The text line under `box`, straightened; vertical lines are turned upright."""
    w = float(np.linalg.norm(box[1] - box[0]))
    h = float(np.linalg.norm(box[3] - box[0]))
    tw, th = max(1, int(round(w))), max(1, int(round(h)))
    crop = imaging.warp_quad(img, box, tw, th)
    if th / max(tw, 1) >= 1.5:
        crop = np.rot90(crop)
    return crop


# ----------------------------------------------------------- recognition
def rec_preprocess(crops: list[np.ndarray]) -> np.ndarray:
    """(N,3,48,W) float32: each crop scaled to height 48, normalised to [-1, 1], zero padded."""
    ims = []
    for c in crops:
        h, w = c.shape[:2]
        nw = int(min(REC_MAX_WIDTH, max(8, math.ceil(REC_HEIGHT * w / max(h, 1)))))
        r = imaging.resize_rgb(c, nw, REC_HEIGHT, "bilinear").astype(np.float32) / 255.0
        ims.append(((r[:, :, ::-1] - 0.5) / 0.5).transpose(2, 0, 1))
    width = max(i.shape[2] for i in ims)
    batch = np.zeros((len(ims), 3, REC_HEIGHT, width), np.float32)
    for k, i in enumerate(ims):
        batch[k, :, :, : i.shape[2]] = i
    return batch


def ctc_decode(prob: np.ndarray, chars: list[str]) -> tuple[str, float]:
    """Greedy CTC: argmax per step, merge repeats, drop blanks (class 0). `chars[k-1]` is class k.
    Returns (text, mean probability of the emitted characters)."""
    idx = prob.argmax(-1)
    conf = prob.max(-1)
    text, scores, last = [], [], -1
    for k, p in zip(idx.tolist(), conf.tolist(), strict=True):
        if k != last and k != 0 and k - 1 < len(chars):
            text.append(chars[k - 1])
            scores.append(p)
        last = k
    return "".join(text), (float(np.mean(scores)) if scores else 0.0)


class Engine:
    """The two sessions and the character list (class 0 = blank; then the dictionary; then a space)."""

    def __init__(self, base: Path | None = None) -> None:
        base = runtime.model_dir("paddleocr") if base is None else base
        self.det = runtime.session(base / "detection/v3/det.onnx")
        self.rec = runtime.session(base / "languages/latin/rec.onnx")
        raw = (base / "languages/latin/dict.txt").read_text(encoding="utf-8")
        self.chars = [c for c in raw.split("\n")]
        if self.chars and self.chars[-1] == "":
            self.chars.pop()
        self.chars = [c.rstrip("\r") for c in self.chars] + [" "]
        self.lock = threading.Lock()

    def detect(self, img: np.ndarray, lim: Limits) -> list[np.ndarray]:
        x, sx, sy = det_preprocess(img)
        prob = self.det.run(None, {self.det.get_inputs()[0].name: x})[0][0, 0]
        return det_boxes(prob, sx, sy, max_boxes=lim.ocr_max_boxes)

    def recognise(self, crops: list[np.ndarray], deadline: Deadline | None = None) -> list[tuple[str, float]]:
        out: list[tuple[str, float] | None] = [None] * len(crops)
        order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1] / max(crops[i].shape[0], 1))
        for k in range(0, len(order), 8):
            if deadline is not None:
                deadline.check("OCR")
            ids = order[k : k + 8]
            batch = rec_preprocess([crops[i] for i in ids])
            probs = self.rec.run(None, {self.rec.get_inputs()[0].name: batch})[0]
            for i, p in zip(ids, probs, strict=True):
                out[i] = ctc_decode(p, self.chars)
        return out  # type: ignore[return-value]


_ENGINE: Engine | None = None
_ELOCK = threading.Lock()


def engine() -> Engine:
    global _ENGINE
    with _ELOCK:
        if _ENGINE is None:
            _ENGINE = Engine()
        return _ENGINE


def reading_order(lines: list[Line]) -> list[list[Line]]:
    """Group boxes into text rows (vertical centres closer than half a line height) and sort."""
    if not lines:
        return []
    med = float(np.median([ln.h for ln in lines])) or 1.0
    rows: list[list[Line]] = []
    for ln in sorted(lines, key=lambda x: (x.cy, x.cx)):
        if rows and abs(ln.cy - float(np.mean([r.cy for r in rows[-1]]))) < 0.5 * med:
            rows[-1].append(ln)
        else:
            rows.append([ln])
    return [sorted(r, key=lambda x: x.cx) for r in rows]


def unreadable(width: int, height: int, text: str, score: float) -> bool:
    """A text box the recogniser (Latin letters) got next to nothing out of: far fewer characters than
    its shape holds, or a low score. Short boxes say nothing."""
    shape = width / max(height, 1)
    if shape < 4:
        return False
    density = len("".join(text.split())) / shape
    return density < 0.7 or score < 0.6 or (score < 0.85 and density < 1.2)


def read_image(img: np.ndarray, lim: Limits = DEFAULT, deadline: Deadline | None = None,
               eng: Engine | None = None, unread: list | None = None) -> list[Line]:
    eng = eng or engine()
    with eng.lock:
        boxes = eng.detect(img, lim)
        if not boxes:
            return []
        crops = [crop_box(img, b) for b in boxes]
        recs = eng.recognise(crops, deadline)
    if unread is not None:
        unread += [b for b, c, (text, score) in zip(boxes, crops, recs, strict=True)
                   if unreadable(c.shape[1], c.shape[0], text, score)]
    lines = []
    for b, (text, score) in zip(boxes, recs, strict=True):
        text = clean_line(text)
        if not text or score < REC_SCORE_MIN:
            continue
        c = b.mean(0)
        lines.append(Line(text, score, float(c[0]), float(c[1]), float(np.linalg.norm(b[3] - b[0])), b))
    return lines


def lines_text(lines: list[Line]) -> str:
    return "\n".join(" ".join(ln.text for ln in row) for row in reading_order(lines))


def extract_image(path: str | Path, lim: Limits = DEFAULT, deadline: Deadline | None = None) -> Extraction:
    img = imaging.load_rgb(path, lim)
    return from_array(img, lim, deadline, "image")


def from_array(img: np.ndarray, lim: Limits, deadline: Deadline | None, locator: str) -> Extraction:
    from archive.files.base import chunk_text

    unread: list = []
    lines = read_image(img, lim, deadline, unread=unread)
    out = Extraction(info={"ocr_lines": len(lines), "ocr_mean_conf": round(float(np.mean([ln.score for ln in lines])), 3) if lines else 0.0})
    text = lines_text(lines)
    out.segments = [Segment(locator, c) for c in chunk_text(text)]
    if unread:
        out.warnings.append("some text in the picture could not be read (the bundled recogniser reads Latin letters only)")
    return out


def check_dictionary(chars: list[str], letters: str = "àâäáãåæçèéêëìíîïñòóôõöøœùúûüýÿßąćęłńśźżčďěňřšťžůőűăîâșțşţğıİ") -> list[str]:
    """Letters of `letters` that the dictionary lacks."""
    have = set(chars)
    return [c for c in letters if c not in have]


__all__ = ["Engine", "FileError", "Line", "check_dictionary", "ctc_decode", "det_boxes", "engine", "extract_image",
           "from_array", "label_components", "lines_text", "read_image", "reading_order"]
