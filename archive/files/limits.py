"""Limits for files, which are untrusted input. One place; tests build a `Limits` with small values."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    max_bytes: int = 100 * 1024 * 1024  # files_max_mb overrides it
    max_pdf_pages: int = 500
    max_text_chars: int = 3_000_000  # extracted text per file, all processors together
    max_segments: int = 4000  # chunks per file
    max_name_chars: int = 200
    max_note_chars: int = 2000
    max_pixels: int = 60_000_000  # decoded image pixels (a header claiming more is refused unread)
    max_image_side: int = 30_000
    max_audio_seconds: int = 4 * 3600
    max_pcm_bytes: int = 600 * 1024 * 1024  # decoded 16 kHz mono 16-bit PCM
    max_zip_entries: int = 2000
    max_zip_part_bytes: int = 64 * 1024 * 1024  # one unpacked part
    max_zip_total_bytes: int = 200 * 1024 * 1024  # all parts read
    max_zip_ratio: int = 200  # unpacked / packed for a part of more than 1 MiB
    max_xml_depth: int = 200
    process_seconds: int = 1800  # wall clock per processor and file
    convert_seconds: int = 900  # ffmpeg / afconvert
    ocr_max_boxes: int = 400  # text boxes recognised per image
    ocr_pdf_images: int = 40  # scanned pages sent to OCR per PDF


DEFAULT = Limits()


def with_max_mb(mb: int) -> Limits:
    from dataclasses import replace

    return replace(DEFAULT, max_bytes=int(mb) * 1024 * 1024)
