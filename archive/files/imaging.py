"""Picture loading and resizing for the OCR and photo processors. Pillow (decoding, EXIF
orientation, resizing) is imported inside the functions; everything after decoding is numpy."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from archive.errors import FileError, FileLimitError, ProcessorUnavailable
from archive.files.base import check_image_header, check_size
from archive.files.limits import DEFAULT, Limits


def pil():
    try:
        from PIL import Image
    except ImportError as exc:
        raise ProcessorUnavailable("picture reading needs Pillow: pip install 'archive[files]' (or: pip install Pillow)") from exc
    return Image


def to_rgb_array(im, lim: Limits = DEFAULT) -> np.ndarray:
    """A PIL image as uint8 (H, W, 3): EXIF orientation applied, transparency over white."""
    from PIL import Image, ImageOps

    try:
        im = ImageOps.exif_transpose(im)
    except Exception:
        pass
    if im.width * im.height > lim.max_pixels:
        raise FileLimitError(f"the picture has {im.width * im.height} pixels; the limit is {lim.max_pixels}")
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_rgb(path: str | Path, lim: Limits = DEFAULT) -> np.ndarray:
    """Decode a picture file to uint8 (H, W, 3). The header is checked first (pixel limit), then
    Pillow's own decompression-bomb guard is set to the same limit."""
    Image = pil()
    check_size(path, lim)
    check_image_header(path, lim)
    Image.MAX_IMAGE_PIXELS = lim.max_pixels
    try:
        with Image.open(path) as im:
            im.load()
            return to_rgb_array(im, lim)
    except (FileError, FileLimitError):
        raise
    except Image.DecompressionBombError as exc:
        raise FileLimitError(f"decompression bomb: {exc}") from exc
    except Exception as exc:
        raise FileError(f"the picture cannot be decoded ({type(exc).__name__})") from exc


def resize_rgb(arr: np.ndarray, width: int, height: int, resample: str = "bilinear") -> np.ndarray:
    """Resize a (H, W, C) uint8 array. Pillow when it is installed (bilinear/bicubic like the
    reference pipelines), else a numpy bilinear fallback."""
    width, height = max(1, int(width)), max(1, int(height))
    if arr.shape[1] == width and arr.shape[0] == height:
        return arr
    try:
        from PIL import Image

        mode = {"bilinear": Image.Resampling.BILINEAR, "bicubic": Image.Resampling.BICUBIC}[resample]
        return np.asarray(Image.fromarray(arr).resize((width, height), mode))
    except ImportError:
        h, w = arr.shape[:2]
        ys = (np.arange(height) + 0.5) * h / height - 0.5
        xs = (np.arange(width) + 0.5) * w / width - 0.5
        y0 = np.clip(np.floor(ys).astype(int), 0, h - 1)
        x0 = np.clip(np.floor(xs).astype(int), 0, w - 1)
        y1, x1 = np.clip(y0 + 1, 0, h - 1), np.clip(x0 + 1, 0, w - 1)
        fy = np.clip(ys - y0, 0, 1)[:, None, None]
        fx = np.clip(xs - x0, 0, 1)[None, :, None]
        a = arr.astype(np.float32)
        top = a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx
        bot = a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx
        return np.clip(top * (1 - fy) + bot * fy + 0.5, 0, 255).astype(np.uint8)


def warp_quad(arr: np.ndarray, quad: np.ndarray, width: int, height: int) -> np.ndarray:
    """The quadrilateral `quad` (4x2: upper left, upper right, lower right, lower left) of the
    picture, straightened to width x height. Pillow when present; else an axis-aligned crop."""
    width, height = max(1, int(width)), max(1, int(height))
    try:
        from PIL import Image

        q = quad.astype(float)
        data = (q[0, 0], q[0, 1], q[3, 0], q[3, 1], q[2, 0], q[2, 1], q[1, 0], q[1, 1])
        im = Image.fromarray(arr).transform((width, height), Image.Transform.QUAD, data, Image.Resampling.BICUBIC)
        return np.asarray(im)
    except ImportError:
        x0, y0 = np.floor(quad.min(axis=0)).astype(int)
        x1, y1 = np.ceil(quad.max(axis=0)).astype(int)
        h, w = arr.shape[:2]
        crop = arr[max(0, y0) : max(1, min(h, y1)), max(0, x0) : max(1, min(w, x1))]
        return resize_rgb(crop, width, height)
