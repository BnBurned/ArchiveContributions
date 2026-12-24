"""Running the processors on one file: no database, no locks. Input: a file record, the path of the
original and the switches; output: a `Result` that the memory commits in one transaction.

The states a processor can end in (stored in `files.procs`):
  done            ran and found something            empty        ran and found nothing
  pending         switch on, not run yet             off          switch was off (runs later when turned on)
  n/a             does not apply to this kind        unavailable: library, model or converter missing (retryable)
  error: ...      this file cannot be read (final)   limit: ...   a limit stopped it (final)
  skipped: ...    a precondition is missing
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from archive.errors import FileError, FileLimitError, ProcessorUnavailable
from archive.files.base import Cancel, Deadline, Segment, clean_line, never
from archive.files.limits import Limits
from archive.files.store import FileRec

SWITCH = {"text": "files_text", "ocr": "files_ocr", "audio": "files_audio", "photo": "files_photo", "music": "files_music"}
ORDER = ("text", "ocr", "audio", "music", "photo")
RETRY = (None, "pending", "off", "unavailable")  # states that run again when the switch is on


def applicable(kind: str) -> tuple[str, ...]:
    return {
        "text": ("text",), "docx": ("text",), "pdf": ("text", "ocr"), "image": ("ocr", "photo"),
        "audio": ("audio", "music"), "music": ("audio", "music"), "video": ("audio",),
    }.get(kind, ())


def initial_procs(kind: str, s: dict) -> dict[str, str]:
    return {p: ("pending" if s[SWITCH[p]] else "off") for p in applicable(kind)}


def state_group(state: str | None) -> str | None:
    return None if state is None else state.split(":", 1)[0]


def todo(rec: FileRec, s: dict) -> list[str]:
    """Processors to run now: applicable, switched on, and in a state that runs again."""
    if not s["files"]:
        return []
    return [p for p in ORDER if p in applicable(rec.kind) and s[SWITCH[p]] and state_group(rec.procs.get(p)) in RETRY]


@dataclass
class Result:
    states: dict[str, str] = field(default_factory=dict)
    segments: dict[str, list[Segment]] = field(default_factory=dict)  # per processor
    info: dict = field(default_factory=dict)
    kind: str | None = None
    image_vec: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)


def _msg(prefix: str, exc: Exception) -> str:
    return f"{prefix}: {clean_line(str(exc), 200)}"


def decide_audio_kind(rec: FileRec, path: Path, s: dict, tags: dict | None) -> str:
    """music or audio (speech) for a sound file, by the pinned kind, else tags and extension."""
    from archive.files import music

    if rec.info.get("kind_pinned"):
        return rec.kind
    if s["files_music"] and not s["files_audio"]:
        return "music"
    if s["files_audio"] and not s["files_music"]:
        return "audio"
    if tags is None:
        try:
            tags = music.read_tags(path)
        except (FileError, ProcessorUnavailable):
            tags = {}
    return "music" if music.looks_like_music(tags, path.suffix) else "audio"


def run(rec: FileRec, path: Path, s: dict, lim: Limits, cancel: Cancel = never) -> Result:
    """Run what `todo` names. Never raises for a bad file: the state records why."""
    res = Result()
    kind = rec.kind
    procs = todo(rec, s)
    if not procs:
        return res
    from archive.files import text as T

    scanned: list[int] | None = rec.info.get("scanned")
    if kind in ("audio", "music") and any(p in procs for p in ("audio", "music")):
        new = decide_audio_kind(rec, path, s, None)
        if new != kind:
            res.kind = kind = new
        loser = "audio" if kind == "music" else "music"
        res.states[loser] = "n/a"
        procs = [p for p in procs if p != loser]
    for proc in procs:
        dl = Deadline(lim.process_seconds, cancel)
        try:
            if proc == "text":
                ex, sc = T.extract(kind, path, lim, dl)
                res.segments["text"] = ex.segments
                res.warnings += ex.warnings
                res.info.update({k: v for k, v in ex.info.items() if k in ("pages", "encoding", "empty_pages", "parts")})
                if kind == "pdf":
                    scanned = sc
                    res.info["scanned"] = sc[:2000]
                res.states["text"] = "done" if ex.segments else "empty"
            elif proc == "ocr":
                res.states["ocr"], segs = _ocr(rec, kind, path, lim, dl, scanned, res, s)
                if segs:
                    res.segments["ocr"] = segs
            elif proc == "audio":
                from archive.files import audio

                ex = audio.extract_audio(path, s["files_audio_language"], lim, dl)
                res.segments["audio"] = ex.segments
                res.warnings += ex.warnings
                res.info.update({k: v for k, v in ex.info.items() if k in ("seconds", "languages", "silent_windows", "dropped_windows")})
                res.states["audio"] = "done" if ex.segments else "empty"
            elif proc == "music":
                from archive.files import music

                ex = music.extract_music(path, lim)
                res.segments["music"] = ex.segments
                res.info["tags"] = ex.info.get("tags", {})
                res.states["music"] = "done" if ex.segments else "empty"
            elif proc == "photo":
                from archive.files import photo

                res.image_vec = photo.embed_image_file(path, lim, dl)
                res.states["photo"] = "done"
        except ProcessorUnavailable as exc:
            res.states[proc] = _msg("unavailable", exc)
        except FileLimitError as exc:
            res.states[proc] = _msg("limit", exc)
        except FileError as exc:
            res.states[proc] = _msg("error", exc)
        except MemoryError:
            res.states[proc] = "limit: not enough memory"
        except Exception as exc:  # a library failing on a damaged file: the type only, never its text
            res.states[proc] = f"error: {type(exc).__name__}"
    return res


def _ocr(rec: FileRec, kind: str, path: Path, lim: Limits, dl: Deadline, scanned, res: Result, s: dict):
    from archive.files import ocr
    from archive.files.base import chunk_text

    if kind == "image":
        ex = ocr.extract_image(path, lim, dl)
        return ("done" if ex.segments else "empty"), ex.segments
    if kind != "pdf":
        return "n/a", []
    text_state = res.states.get("text", rec.procs.get("text"))
    if state_group(text_state) in ("error", "limit"):  # unreadable file: there are no pages to look at
        return "skipped: the PDF could not be read, so its pages were not checked", []
    if state_group(text_state) not in ("done", "empty") or scanned is None:
        return ("skipped: PDF pages are read together with files_text" if not s["files_text"] else "pending"), []
    if not scanned:
        return "empty", []
    from archive.files import text as T

    pages, warn = T.pdf_page_images(path, scanned, lim, dl)
    res.warnings += warn
    segs: list[Segment] = []
    for no in sorted(pages):
        parts = []
        for im in pages[no]:
            from archive.files import imaging

            arr = imaging.to_rgb_array(im, lim)
            lines = ocr.read_image(arr, lim, dl)
            if lines:
                parts.append(ocr.lines_text(lines))
        segs += [Segment(f"page {no}", c) for c in chunk_text("\n".join(parts))]
    return ("done" if segs else "empty"), segs
