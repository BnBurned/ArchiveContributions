"""vB4.2: files in the memory (documents, pictures, speech, music). Nothing here is imported unless
a memory has the `files` switch on or already holds files; see archive/files/store.py and
archive/vb42.py. Every processor module imports its libraries lazily, inside its functions."""

from __future__ import annotations

PROCESSORS = ("text", "ocr", "audio", "photo", "music")
