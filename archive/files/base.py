"""Shared pieces of the file processors: segments, kind detection, text hygiene, chunking.

Standard library only (numpy is not needed here). A processor is a function
`extract(path, limits, cancel) -> Extraction`; it raises `FileError`/`FileLimitError` for a file it
cannot or may not read and `ProcessorUnavailable` when a library or model is missing.
"""

from __future__ import annotations

import re
import struct
import time
import unicodedata
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from archive.errors import FileError, FileLimitError
from archive.files.limits import DEFAULT, Limits

KINDS = ("text", "pdf", "docx", "image", "audio", "music", "video", "other")
TEXT_EXT = {".txt", ".md", ".markdown", ".text"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif", ".tiff"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus", ".wma", ".aiff", ".aif", ".caf", ".amr"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".3gp"}
MUSIC_EXT = {".mp3", ".m4a", ".flac", ".ogg", ".oga", ".opus", ".wma", ".aac", ".wav", ".aiff", ".aif"}


@dataclass(frozen=True)
class Segment:
    """A piece of a file's content: where it came from (a page, a time span) and its text."""

    locator: str  # "sayfa 2", "bölüm 3", "00:30-01:00", "resim"
    text: str


@dataclass
class Extraction:
    segments: list[Segment] = field(default_factory=list)
    info: dict = field(default_factory=dict)  # small facts: pages, language, duration, tags
    warnings: list[str] = field(default_factory=list)


Cancel = Callable[[], bool]


def never() -> bool:
    return False


class Deadline:
    """Wall-clock limit and cancel flag, checked between pages and windows."""

    def __init__(self, seconds: float, cancel: Cancel = never) -> None:
        self.end = time.monotonic() + seconds
        self.cancel = cancel

    def check(self, what: str = "processing") -> None:
        if self.cancel():
            raise FileError(f"{what} was cancelled")
        if time.monotonic() > self.end:
            raise FileLimitError(f"{what} took longer than the time limit")


# ------------------------------------------------------------------- kinds
def head_bytes(path: str | Path, n: int = 4096) -> bytes:
    with open(path, "rb") as f:
        return f.read(n)


def sniff(head: bytes) -> str | None:
    """Container or format from the first bytes; None when unknown."""
    if head.startswith(b"%PDF-") or b"%PDF-" in head[:1024]:
        return "pdf"
    if head.startswith(b"PK\x03\x04") or head.startswith(b"PK\x05\x06"):
        return "zip"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if head.startswith(b"BM") and len(head) > 26:
        return "bmp"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[:3] == b"ID3" or (len(head) > 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return "mp3"
    if head[4:8] == b"ftyp":
        return "mp4"
    if head[:4] == b"OggS":
        return "ogg"
    if head[:4] == b"fLaC":
        return "flac"
    if head[:4] == b"\x1aE\xdf\xa3":
        return "mkv"
    if head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"):
        return "aiff"
    return None


def looks_like_text(head: bytes) -> bool:
    if b"\x00" in head and not (head.startswith((b"\xff\xfe", b"\xfe\xff"))):
        return False
    return True


def detect_kind(path: str | Path, head: bytes | None = None) -> str:
    """The kind of a file by its first bytes first and its extension second.
    text | pdf | docx | image | audio | video | other. ("music" is decided later from the tags.)"""
    p = Path(path)
    head = head_bytes(p) if head is None else head
    ext = p.suffix.lower()
    s = sniff(head)
    if s == "pdf":
        return "pdf"
    if s == "zip":
        return "docx" if _zip_is_docx(p) or ext == ".docx" else "other"
    if s in ("png", "jpeg", "gif", "bmp", "webp", "tiff"):
        return "image"
    if s in ("wav", "mp3", "ogg", "flac", "aiff"):
        return "audio"
    if s in ("mp4", "mkv"):
        return "audio" if ext in AUDIO_EXT else "video"
    if ext in TEXT_EXT:
        return "text" if looks_like_text(head) else "other"
    # the extension says what the file claims to be; the processor then reports a damaged file
    if ext == ".pdf":
        return "pdf"
    if ext == ".docx":
        return "docx"
    if ext in IMAGE_EXT:
        return "image"
    if ext in AUDIO_EXT:
        return "audio"
    if ext in VIDEO_EXT:
        return "video"
    return "other"


def _zip_is_docx(p: Path) -> bool:
    try:
        with zipfile.ZipFile(p) as z:
            names = set(z.namelist())
        return "[Content_Types].xml" in names and "word/document.xml" in names
    except (zipfile.BadZipFile, OSError):
        return False


# --------------------------------------------------------------- image header
def image_size(head: bytes) -> tuple[int, int] | None:
    """(width, height) claimed by an image header, read without decoding; None if not understood."""
    try:
        if head.startswith(b"\x89PNG\r\n\x1a\n") and head[12:16] == b"IHDR":
            return struct.unpack(">II", head[16:24])
        if head[:6] in (b"GIF87a", b"GIF89a"):
            return struct.unpack("<HH", head[6:10])
        if head.startswith(b"BM"):
            w, h = struct.unpack("<ii", head[18:26])
            return abs(w), abs(h)
        if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
            kind = head[12:16]
            if kind == b"VP8 ":
                w, h = struct.unpack("<HH", head[26:30])
                return w & 0x3FFF, h & 0x3FFF
            if kind == b"VP8L":
                b = struct.unpack("<I", head[21:25])[0]
                return (b & 0x3FFF) + 1, ((b >> 14) & 0x3FFF) + 1
            if kind == b"VP8X":
                w = int.from_bytes(head[24:27], "little") + 1
                h = int.from_bytes(head[27:30], "little") + 1
                return w, h
        if head.startswith(b"\xff\xd8"):
            i = 2
            while i + 9 < len(head):
                if head[i] != 0xFF:
                    i += 1
                    continue
                marker = head[i + 1]
                if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                    i += 2
                    continue
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                    h, w = struct.unpack(">HH", head[i + 5 : i + 9])
                    return w, h
                (seg,) = struct.unpack(">H", head[i + 2 : i + 4])
                i += 2 + seg
        if head[:4] in (b"II*\x00", b"MM\x00*"):
            return _tiff_size(head)
    except (struct.error, IndexError):
        return None
    return None


def _tiff_size(head: bytes) -> tuple[int, int] | None:
    end = "<" if head[:2] == b"II" else ">"
    (off,) = struct.unpack(end + "I", head[4:8])
    if off + 2 > len(head):
        return None
    (n,) = struct.unpack(end + "H", head[off : off + 2])
    w = h = None
    for k in range(min(n, 64)):
        e = head[off + 2 + 12 * k : off + 14 + 12 * k]
        if len(e) < 12:
            break
        tag, typ = struct.unpack(end + "HH", e[:4])
        val = struct.unpack(end + ("H" if typ == 3 else "I"), e[8:10] if typ == 3 else e[8:12])[0]
        if tag == 256:
            w = val
        elif tag == 257:
            h = val
    return (w, h) if w and h else None


def check_image_header(path: str | Path, lim: Limits = DEFAULT) -> tuple[int, int]:
    """Refuse an image whose header claims too many pixels before any library decodes it."""
    size = image_size(head_bytes(path, 1 << 16))
    if size is None:
        raise FileError("the image header is not understood (damaged or unsupported format)")
    w, h = size
    if w <= 0 or h <= 0 or w > lim.max_image_side or h > lim.max_image_side or w * h > lim.max_pixels:
        raise FileLimitError(f"the image claims {w}x{h} pixels; the limit is {lim.max_pixels} pixels")
    return w, h


# ---------------------------------------------------------------- text hygiene
_BAD = {"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn"}
_WS = re.compile(r"\s+")


def clean_line(s: str, limit: int | None = None) -> str:
    """One line: control, format and line-separator characters become spaces, runs of white space
    one space. A file can therefore never open a new line of the rendering."""
    out = []
    for ch in s:
        if ch in " \t":
            out.append(" ")
        elif unicodedata.category(ch) in _BAD:
            out.append(" ")
        else:
            out.append(ch)
    t = _WS.sub(" ", "".join(out)).strip()
    if limit is not None and len(t) > limit:
        t = t[: max(0, limit - 1)].rstrip() + "…"
    return t


def clean_name(name: str, limit: int = DEFAULT.max_name_chars) -> str:
    """A display name: last path component, one line, no brackets, commas or at-signs (they would
    close or split the header "[dosya NAME, LOCATOR @ DATE]")."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    base = clean_line(base, limit)
    for a, b in (("[", "("), ("]", ")"), (",", ";"), ("@", "_")):
        base = base.replace(a, b)
    base = base.lstrip(".") or "dosya"
    return base


def strip_xml_text(s: str) -> str:
    """Characters that are not allowed in XML 1.0 or are controls, removed from extracted text."""
    return "".join(ch for ch in s if ch in "\n\t" or unicodedata.category(ch) not in ("Cc", "Cs", "Co", "Cn"))


# ---------------------------------------------------------------------- chunks
def chunk_text(text: str, cap: int = 1000) -> list[str]:
    """Pieces of at most `cap` characters, cut at blank lines, then lines, then sentences, then
    hard. Order is kept; empty pieces are dropped."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    if len(text) <= cap:
        return [text]
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= cap:
            units.append(para)
            continue
        for line in para.split("\n"):
            line = line.strip()
            if len(line) <= cap:
                if line:
                    units.append(line)
                continue
            for sent in re.split(r"(?<=[.!?])\s+", line):
                while len(sent) > cap:
                    units.append(sent[:cap])
                    sent = sent[cap:]
                if sent:
                    units.append(sent)
    out: list[str] = []
    for u in units:
        if out and len(out[-1]) + 1 + len(u) <= cap:
            out[-1] += "\n" + u
        else:
            out.append(u)
    return out


def segments_from_text(text: str, locator: str, cap: int = 1000) -> list[Segment]:
    return [Segment(locator, c) for c in chunk_text(text, cap)]


def check_size(path: str | Path, lim: Limits) -> int:
    try:
        n = Path(path).stat().st_size
    except OSError as exc:
        raise FileError(f"cannot read {path}: {exc}") from exc
    if n > lim.max_bytes:
        raise FileLimitError(f"file is {n} bytes; the limit is {lim.max_bytes} bytes (files_max_mb)")
    return n
