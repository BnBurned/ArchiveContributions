"""Music processor: tags only (tinytag): title, artist, album, year, duration. No audio analysis.
The text kept for search is one line made of those fields; neighbouring turns are added at render."""

from __future__ import annotations

from pathlib import Path

from archive.errors import FileError, ProcessorUnavailable
from archive.files.base import MUSIC_EXT, Extraction, Segment, check_size, clean_line
from archive.files.limits import DEFAULT, Limits

SPEECH_GENRES = ("podcast", "speech", "audiobook", "audio book", "spoken", "voice memo", "voice")


def read_tags(path: str | Path, lim: Limits = DEFAULT) -> dict:
    try:
        from tinytag import TinyTag
    except ImportError as exc:
        raise ProcessorUnavailable("music tags need tinytag: pip install 'archive[files]' (or: pip install tinytag)") from exc
    check_size(path, lim)
    try:
        t = TinyTag.get(str(path))
    except Exception as exc:
        raise FileError(f"the tags cannot be read ({type(exc).__name__})") from exc
    out = {"title": t.title, "artist": t.artist, "album": t.album, "year": t.year, "genre": t.genre,
           "duration": t.duration}
    return {k: (clean_line(str(v), 200) if isinstance(v, str) else v) for k, v in out.items() if v not in (None, "")}


def looks_like_music(tags: dict, ext: str) -> bool:
    """Tags first, extension second: an artist or album tag (and no speech genre) means music; a
    title alone in a music container also does; a file without tags is speech."""
    genre = str(tags.get("genre", "")).lower()
    if any(g in genre for g in SPEECH_GENRES):
        return False
    if tags.get("artist") or tags.get("album"):
        return True
    return bool(tags.get("title")) and ext.lower() in MUSIC_EXT


def duration_text(sec: float | None) -> str:
    if not sec:
        return ""
    s = int(round(sec))
    return f"{s // 60}:{s % 60:02d}"


def line_of(tags: dict) -> str:
    parts = []
    for key, label in (("title", "title"), ("artist", "artist"), ("album", "album"), ("year", "year")):
        if tags.get(key):
            parts.append(f"{label}: {tags[key]}")
    d = duration_text(tags.get("duration"))
    if d:
        parts.append(f"duration: {d}")
    return "; ".join(parts)


def extract_music(path: str | Path, lim: Limits = DEFAULT) -> Extraction:
    tags = read_tags(path, lim)
    ex = Extraction(info={"tags": tags})
    line = line_of(tags)
    if line:
        ex.segments = [Segment("tags", line)]
    return ex
