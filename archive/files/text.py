"""Text processor: TXT/MD, PDF (pypdf) and DOCX (zipfile + xml.etree, standard library only).

    extract_text_file(path, lim, deadline) -> Extraction      TXT, MD
    extract_docx(path, lim, deadline) -> Extraction           DOCX
    extract_pdf(path, lim, deadline) -> (Extraction, scanned) PDF; `scanned` lists the page numbers
                                                              (1-based) that had no text
    pdf_page_images(path, pages, lim, deadline) -> {page: [PIL images]}   for the OCR processor

Everything read from a file is treated as data. Limits: archive/files/limits.py.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from archive.errors import FileError, FileLimitError, ProcessorUnavailable
from archive.files.base import Deadline, Extraction, Segment, check_size, chunk_text, segments_from_text, strip_xml_text
from archive.files.encoding import decode, guess
from archive.files.limits import DEFAULT, Limits

_BOMS = ((b"\xef\xbb\xbf", "utf-8-sig"), (b"\xff\xfe\x00\x00", "utf-32"), (b"\x00\x00\xfe\xff", "utf-32"),
         (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16"))


def decode_text(raw: bytes, whole: bool = True) -> tuple[str, str, bool]:
    """(text, encoding, sure): a byte order mark decides; else strict UTF-8; else the legacy code page
    the text looks most like (`encoding.guess`), with undefined bytes replaced."""
    for bom, enc in _BOMS:
        if raw.startswith(bom):
            try:
                return decode(raw, enc, whole), enc, True
            except UnicodeDecodeError:
                break
    if b"\0" not in raw:
        try:
            return decode(raw, "utf-8", whole), "utf-8", True
        except UnicodeDecodeError:
            pass
    enc, sure = guess(raw, whole)
    return decode(raw, enc, whole, "replace"), enc, sure


def _limit_segments(segs: list[Segment], lim: Limits, out: Extraction) -> list[Segment]:
    total = 0
    kept: list[Segment] = []
    for s in segs:
        if len(kept) >= lim.max_segments or total + len(s.text) > lim.max_text_chars:
            out.warnings.append(f"text limit reached; {len(kept)} parts kept, the rest dropped")
            break
        total += len(s.text)
        kept.append(s)
    return kept


# ---------------------------------------------------------------- TXT, MD
def extract_text_file(path: str | Path, lim: Limits = DEFAULT, deadline: Deadline | None = None) -> Extraction:
    check_size(path, lim)
    with open(path, "rb") as f:
        raw = f.read(lim.max_text_chars * 4 + 4)
    text, enc, sure = decode_text(raw, len(raw) < lim.max_text_chars * 4 + 4)
    out = Extraction(info={"encoding": enc})
    if not sure:
        out.warnings.append(f"the text encoding was guessed ({enc}); some characters may be wrong")
    text = strip_xml_text(text)
    if len(text) > lim.max_text_chars:
        text = text[: lim.max_text_chars]
        out.warnings.append("file is longer than the text limit; the beginning was kept")
    out.segments = _limit_segments([Segment(f"section {k}", c) for k, c in enumerate(chunk_text(text), 1)], lim, out)
    return out


# ------------------------------------------------------------------- DOCX
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_DTD = re.compile(rb"<!\s*(DOCTYPE|ENTITY|ELEMENT|ATTLIST|NOTATION)", re.I)
_PARTS = (  # (name test, label)
    (lambda n: n == "word/document.xml", "body"),
    (lambda n: re.fullmatch(r"word/header\d*\.xml", n) is not None, "header"),
    (lambda n: re.fullmatch(r"word/footer\d*\.xml", n) is not None, "footer"),
    (lambda n: n in ("word/footnotes.xml", "word/endnotes.xml"), "footnote"),
)


def _read_part(z: zipfile.ZipFile, zi: zipfile.ZipInfo, lim: Limits, used: list[int]) -> bytes:
    """One part of the archive with a cap on the bytes really produced (declared sizes are not
    trusted), a ratio check and a total cap."""
    if zi.file_size > lim.max_zip_part_bytes:
        raise FileLimitError(f"zip part {zi.filename!r} declares {zi.file_size} bytes; refused")
    if zi.file_size > (1 << 20) and zi.compress_size and zi.file_size / zi.compress_size > lim.max_zip_ratio:
        raise FileLimitError(f"zip part {zi.filename!r} expands more than {lim.max_zip_ratio} times; refused (zip bomb)")
    with z.open(zi) as f:
        data = f.read(lim.max_zip_part_bytes + 1)
    if len(data) > lim.max_zip_part_bytes:
        raise FileLimitError(f"zip part {zi.filename!r} is larger than {lim.max_zip_part_bytes} bytes; refused")
    if len(data) > (1 << 20) and zi.compress_size and len(data) / zi.compress_size > lim.max_zip_ratio:
        raise FileLimitError(f"zip part {zi.filename!r} expands more than {lim.max_zip_ratio} times; refused (zip bomb)")
    used[0] += len(data)
    if used[0] > lim.max_zip_total_bytes:
        raise FileLimitError("the unpacked parts together exceed the limit; refused (zip bomb)")
    return data


def _xml_blocks(data: bytes, lim: Limits, deadline: Deadline | None) -> list[str]:
    """Paragraphs (tables: one line per row, cells joined by " | ") of one WordprocessingML part.
    Refuses any DTD or entity declaration before the parser sees the bytes."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff") or data[:1] == b"\x00" or data[:4] in (b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff"):
        raise FileError("the XML part is not UTF-8 (refused)")
    if _DTD.search(data):
        raise FileError("the XML part declares a DTD or entities; refused")
    blocks: list[str] = []
    para: list[str] = []
    cell_stack: list[list[str]] = []  # paragraphs of the open cells
    row_stack: list[list[str]] = []  # cells of the open rows
    depth = 0
    n = 0
    try:
        for ev, el in ET.iterparse(io.BytesIO(data), events=("start", "end")):
            if ev == "start":
                depth += 1
                if depth > lim.max_xml_depth:
                    raise FileLimitError("the XML nests deeper than the limit; refused")
                if el.tag == _W + "tc":
                    cell_stack.append([])
                elif el.tag == _W + "tr":
                    row_stack.append([])
                elif el.tag == _W + "p":
                    para = []
                continue
            depth -= 1
            tag = el.tag
            if tag == _W + "t":
                para.append(el.text or "")
            elif tag in (_W + "tab", _W + "br", _W + "cr", _W + "noBreakHyphen"):
                para.append(" ")
            elif tag == _W + "p":
                text = "".join(para).strip()
                para = []
                if text:
                    if cell_stack:
                        cell_stack[-1].append(text)
                    else:
                        blocks.append(text)
            elif tag == _W + "tc":
                cell = " ".join(cell_stack.pop()) if cell_stack else ""
                if row_stack:
                    row_stack[-1].append(cell)
            elif tag == _W + "tr":
                row = row_stack.pop() if row_stack else []
                line = " | ".join(c for c in row if c)
                if line:
                    if cell_stack:
                        cell_stack[-1].append(line)
                    else:
                        blocks.append(line)
            if tag in (_W + "p", _W + "tr", _W + "tc", _W + "t"):
                el.clear()
            n += 1
            if deadline is not None and n % 5000 == 0:
                deadline.check("DOCX")
    except ET.ParseError as exc:
        raise FileError(f"the DOCX XML is damaged: {exc}") from exc
    return blocks


def extract_docx(path: str | Path, lim: Limits = DEFAULT, deadline: Deadline | None = None) -> Extraction:
    check_size(path, lim)
    out = Extraction()
    try:
        z = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise FileError(f"not a readable DOCX (zip) file: {exc}") from exc
    with z:
        infos = z.infolist()
        if len(infos) > lim.max_zip_entries:
            raise FileLimitError(f"the DOCX has {len(infos)} parts; the limit is {lim.max_zip_entries}")
        by_name = {zi.filename: zi for zi in infos}
        if "word/document.xml" not in by_name:
            raise FileError("not a DOCX file (word/document.xml is missing)")
        used = [0]
        sections: list[tuple[str, str]] = []
        for test, label in _PARTS:
            for name in sorted(n for n in by_name if test(n)):
                try:
                    blocks = _xml_blocks(_read_part(z, by_name[name], lim, used), lim, deadline)
                except (zipfile.BadZipFile, EOFError, OSError, RuntimeError, NotImplementedError) as exc:
                    raise FileError(f"the DOCX part {name!r} cannot be read: {exc}") from exc
                if blocks:
                    sections.append((label, "\n".join(blocks)))
    segs: list[Segment] = []
    for label, text in sections:
        text = strip_xml_text(text)
        if label == "body":
            segs += [Segment(f"section {k}", c) for k, c in enumerate(chunk_text(text), 1)]
        else:
            segs += [Segment(label, c) for c in chunk_text(text)]
    out.segments = _limit_segments(segs, lim, out)
    out.info["parts"] = [label for label, _ in sections]
    return out


# -------------------------------------------------------------------- PDF
def _pypdf():
    try:
        import pypdf
    except ImportError as exc:
        raise ProcessorUnavailable(
            "PDF reading needs pypdf: pip install 'archive[files]' (or: pip install pypdf)"
        ) from exc
    return pypdf


def _open_pdf(path: str | Path, lim: Limits):
    pypdf = _pypdf()
    check_size(path, lim)
    try:
        reader = pypdf.PdfReader(str(path), strict=False)
        if reader.is_encrypted:
            ok = 0
            try:
                ok = reader.decrypt("")
            except Exception as exc:  # unsupported algorithm (needs cryptography), wrong key
                raise FileError(f"the PDF is encrypted and cannot be opened without a password ({exc})") from exc
            if not ok:
                raise FileError("the PDF is encrypted with a password; not read")
        n = len(reader.pages)
    except FileError:
        raise
    except Exception as exc:
        raise FileError(f"the PDF is damaged and cannot be read: {exc}") from exc
    return reader, n


def extract_pdf(path: str | Path, lim: Limits = DEFAULT, deadline: Deadline | None = None) -> tuple[Extraction, list[int]]:
    """Text of every page, page by page. A damaged page is skipped with a warning; pages without
    text are listed in the second result (a scanned page: OCR may read it)."""
    reader, n = _open_pdf(path, lim)
    out = Extraction(info={"pages": n})
    pages = min(n, lim.max_pdf_pages)
    if n > pages:
        out.warnings.append(f"PDF has {n} pages; the first {pages} pages were processed (limit)")
    scanned: list[int] = []
    segs: list[Segment] = []
    bad = 0
    for i in range(pages):
        if deadline is not None:
            deadline.check("PDF")
        try:
            text = reader.pages[i].extract_text() or ""
        except Exception:
            bad += 1
            continue
        text = strip_xml_text(text)
        if not text.strip():
            scanned.append(i + 1)
            continue
        segs += [Segment(f"page {i + 1}", c) for c in chunk_text(text)]
    if bad:
        out.warnings.append(f"{bad} pages could not be read and were skipped")
    out.segments = _limit_segments(segs, lim, out)
    out.info["empty_pages"] = len(scanned)
    return out, scanned


def pdf_page_images(path: str | Path, pages: list[int], lim: Limits = DEFAULT,
                    deadline: Deadline | None = None) -> tuple[dict[int, list], list[str]]:
    """Embedded page images of the given 1-based pages, as PIL images. A page whose image cannot be
    extracted (or claims too many pixels) is left out and named in the warnings."""
    reader, n = _open_pdf(path, lim)
    got: dict[int, list] = {}
    warn: list[str] = []
    for no in pages[: lim.ocr_pdf_images]:
        if deadline is not None:
            deadline.check("PDF images")
        if not 1 <= no <= n:
            continue
        page = reader.pages[no - 1]
        try:
            if _claimed_pixels(page) > lim.max_pixels:
                warn.append(f"page {no}: image too large, OCR not run")
                continue
            imgs = [im.image for im in page.images]
        except Exception as exc:
            warn.append(f"page {no}: could not extract the page image ({type(exc).__name__})")
            continue
        if imgs:
            got[no] = imgs
    if len(pages) > lim.ocr_pdf_images:
        warn.append(f"of {len(pages)} scanned pages, the first {lim.ocr_pdf_images} went to OCR (limit)")
    return got, warn


def _claimed_pixels(page) -> int:
    """Sum of /Width x /Height of the page's image XObjects as the PDF dictionary states them
    (nothing is decoded)."""
    total = 0
    try:
        res = page.get("/Resources")
        xo = res.get_object().get("/XObject") if res is not None else None
        if xo is None:
            return 0
        for _, ref in xo.get_object().items():
            o = ref.get_object()
            if o.get("/Subtype") == "/Image":
                total += int(o.get("/Width", 0)) * int(o.get("/Height", 0))
    except Exception:
        return 0
    return total


def extract(kind: str, path: str | Path, lim: Limits = DEFAULT, deadline: Deadline | None = None):
    """(Extraction, scanned page numbers) for text, docx and pdf files."""
    if kind == "text":
        return extract_text_file(path, lim, deadline), []
    if kind == "docx":
        return extract_docx(path, lim, deadline), []
    if kind == "pdf":
        return extract_pdf(path, lim, deadline)
    raise FileError(f"the text processor does not read {kind!r} files")
