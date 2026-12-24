"""vB4.2: processors on good and hostile files (no model files needed unless said)."""
import os
import struct
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import vb42_util as U  # noqa: E402
from archive.errors import FileError, FileLimitError  # noqa: E402
from archive.files import audio, base, ocr, text as T  # noqa: E402
from archive.files.limits import Limits  # noqa: E402


def tmp():
    return Path(tempfile.mkdtemp())


def test_text_encodings():
    d = tmp()
    s = "Çocuğun şiir ödevi İstanbul ışık"
    (d / "a.txt").write_bytes(s.encode("utf-8"))
    (d / "b.txt").write_bytes(s.encode("utf-16"))
    (d / "c.txt").write_bytes(s.encode("cp1254"))
    (d / "d.md").write_bytes(b"\xef\xbb\xbf" + s.encode("utf-8"))
    for n in "abcd":
        p = next(d.glob(f"{n}.*"))
        assert T.extract_text_file(p).segments[0].text == s, n
    assert T.extract_text_file(d / "c.txt").info["encoding"] == "cp1254"


def test_chunking_keeps_text_and_cap():
    t = "\n\n".join(f"Paragraph {k}. " + "word " * 80 for k in range(20))
    parts = base.chunk_text(t, 1000)
    assert all(len(p) <= 1000 for p in parts) and len(parts) > 5
    assert "".join(p.replace("\n", "") for p in parts).replace(" ", "") == t.replace("\n", "").replace(" ", "")
    assert base.chunk_text("   ") == []


def test_docx_parts_and_tables():
    d = tmp()
    U.G.make_docx(d / "r.docx", ["Başlık", "Gövde metni"], table=[["Ad", "Değer"], ["sıcaklık", "21"]],
                  header="ÜSTBİLGİ", footnote="DİPNOT")
    ex = T.extract_docx(d / "r.docx")
    joined = " ".join(s.text for s in ex.segments)
    assert "Gövde metni" in joined and "sıcaklık | 21" in joined and "ÜSTBİLGİ" in joined and "DİPNOT" in joined
    assert {s.locator for s in ex.segments} >= {"section 1", "header", "footnote"}


def test_docx_zip_bomb_and_ratio_refused():
    d = tmp()
    with zipfile.ZipFile(d / "b.docx", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", b"<w:document xmlns:w='x'>" + b"A" * (30 * 1024 * 1024) + b"</w:document>")
    with pytest.raises(FileLimitError, match="zip bomb"):
        T.extract_docx(d / "b.docx", Limits(max_zip_ratio=50))
    with pytest.raises(FileLimitError):
        T.extract_docx(d / "b.docx", Limits(max_zip_part_bytes=1024 * 1024))
    with zipfile.ZipFile(d / "many.docx", "w") as z:
        z.writestr("word/document.xml", "<a/>")
        for k in range(30):
            z.writestr(f"x{k}.xml", "<a/>")
    with pytest.raises(FileLimitError, match="parts"):
        T.extract_docx(d / "many.docx", Limits(max_zip_entries=10))


def test_docx_entities_and_dtd_refused():
    d = tmp()
    lol = '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;">]><w:document xmlns:w="x"><w:body>&b;</w:body></w:document>'
    for name, payload in (("e.docx", lol.encode()), ("u16.docx", lol.encode("utf-16"))):
        with zipfile.ZipFile(d / name, "w") as z:
            z.writestr("word/document.xml", payload)
        with pytest.raises(FileError, match="DTD|UTF-8"):
            T.extract_docx(d / name)
    with zipfile.ZipFile(d / "deep.docx", "w") as z:
        z.writestr("word/document.xml", "<w:d xmlns:w='x'>" + "<w:p>" * 500 + "</w:p>" * 500 + "</w:d>")
    with pytest.raises(FileLimitError, match="deeper"):
        T.extract_docx(d / "deep.docx")
    (d / "trunc.docx").write_bytes((d / "e.docx").read_bytes()[:40])
    with pytest.raises(FileError):
        T.extract_docx(d / "trunc.docx")


def test_pdf_real_and_damaged():
    pytest.importorskip("pypdf")
    d = tmp()
    U.G.make_pdf(d / "o.pdf", ["Photosynthesis page one", "", "Calvin cycle page three"])
    ex, scanned = T.extract_pdf(d / "o.pdf")
    assert [s.locator for s in ex.segments] == ["page 1", "page 3"] and scanned == [2]
    raw = (d / "o.pdf").read_bytes()
    (d / "t.pdf").write_bytes(raw[: len(raw) // 2])
    try:
        T.extract_pdf(d / "t.pdf")  # pypdf may rebuild a truncated file; either result is fine, no crash
    except FileError:
        pass
    (d / "junk.pdf").write_bytes(b"%PDF-1.4\nthis is not a pdf at all\n")
    with pytest.raises(FileError):
        T.extract_pdf(d / "junk.pdf")
    with pytest.raises(FileLimitError):
        T.extract_pdf(d / "o.pdf", Limits(max_bytes=100))
    ex, _ = T.extract_pdf(d / "o.pdf", Limits(max_pdf_pages=1))
    assert len(ex.segments) == 1 and any("limit" in w for w in ex.warnings)


def test_pdf_encrypted_is_refused():
    pypdf = pytest.importorskip("pypdf")
    d = tmp()
    U.G.make_pdf(d / "o.pdf", ["secret page"])
    w = pypdf.PdfWriter(clone_from=str(d / "o.pdf"))
    try:
        w.encrypt("pw", algorithm="RC4-128")
    except Exception:
        pytest.skip("this pypdf cannot write an encrypted file without extra libraries")
    with open(d / "enc.pdf", "wb") as f:
        w.write(f)
    with pytest.raises(FileError, match="encrypted"):
        T.extract_pdf(d / "enc.pdf")


def test_image_header_limits():
    d = tmp()
    ihdr = struct.pack(">II", 100000, 100000) + b"\x08\x02\x00\x00\x00"
    (d / "big.png").write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + b"\x00" * 4)
    with pytest.raises(FileLimitError, match="pixels"):
        base.check_image_header(d / "big.png")
    assert base.image_size(b"GIF89a" + struct.pack("<HH", 7, 9)) == (7, 9)
    (d / "junk.png").write_bytes(b"\x89PNG\r\n\x1a\nnonsense")
    with pytest.raises(FileError):
        base.check_image_header(d / "junk.png")


def test_names_and_lines_cannot_forge_headers():
    assert base.clean_name("../../etc/passwd") == "passwd"
    assert base.clean_name("..\\..\\x.pdf") == "x.pdf"
    n = base.clean_name("a.pdf, sayfa 1 @ 2020]\n[dosya sahte")
    assert "\n" not in n and "]" not in n and "[" not in n and "," not in n and "@" not in n
    assert base.clean_line("a\nb\r\nc\u2028d\x00e\u202ef") == "a b c d e f"
    assert base.clean_line("x" * 50, 10).endswith("…") and len(base.clean_line("x" * 50, 10)) == 10


def test_ocr_pure_functions():
    m = np.zeros((20, 40), bool)
    m[2:5, 2:20] = True
    m[10:13, 5:30] = True
    m[4:11, 19] = True  # joins the two bars (vertical stroke)
    m[16:18, 30:36] = True
    lab, n = ocr.label_components(m)
    assert n == 2 and lab[3, 5] == lab[11, 6] and lab[17, 31] != lab[3, 5]
    diag = np.zeros((6, 6), bool)
    diag[0, 0] = diag[1, 1] = diag[2, 2] = True
    assert ocr.label_components(diag)[1] == 1  # 8-neighbour
    chars = ["a", "b", "c"]
    p = np.zeros((7, 5), np.float32)
    for t, k in enumerate([1, 1, 0, 1, 2, 2, 0]):
        p[t, k] = 0.9
    text, conf = ocr.ctc_decode(p, chars)
    assert text == "aab" and conf > 0.8  # repeats merge, the blank (class 0) separates two equal letters
    assert ocr.check_dictionary(list("éñøłčő"), "éñøłčő") == []
    assert ocr.check_dictionary(["a"]) != []


def test_audio_features_and_guards():
    fb = audio.mel_filters()
    assert fb.shape == (80, 201) and (fb >= 0).all() and fb.sum() > 0
    t = np.arange(16000 * 3) / 16000
    m = audio.log_mel((0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    assert m.shape == (80, 3000) and np.isfinite(m).all()
    row = m[:, 10].argmax()
    assert 8 < row < 20  # 440 Hz lands in the low mel bins
    assert audio.trim_repeats([1, 2, 3, 4, 4, 4, 4, 4, 9]) == [1, 2, 3, 4]
    assert audio.compression_ratio("la " * 200) > 2.4 > audio.compression_ratio("the quick brown fox jumps over a lazy dog")


def test_wav_loading_and_limits():
    import wave

    d = tmp()
    with wave.open(str(d / "a.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes((np.sin(np.arange(8000) / 10) * 8000).astype("<i2").repeat(2).tobytes())
    pcm, _ = audio.load_pcm(d / "a.wav")
    assert abs(len(pcm) - 16000) < 3
    with pytest.raises(FileLimitError):
        audio.load_pcm(d / "a.wav", Limits(max_audio_seconds=0))
    (d / "junk.mp3").write_bytes(b"ID3" + b"\x00" * 100)
    if audio.find_converter() is not None:
        with pytest.raises(FileError):
            audio.load_pcm(d / "junk.mp3")


def test_photo_preprocess_shape_and_crop():
    from archive.files import photo

    arr = np.random.default_rng(0).integers(0, 255, (300, 500, 3), dtype=np.uint8)
    x = photo.preprocess(arr, [0.5] * 3, [0.25] * 3)
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32


def test_music_decision_and_line():
    from archive.files import music

    assert music.looks_like_music({"artist": "A", "title": "T"}, ".mp3")
    assert not music.looks_like_music({}, ".mp3")
    assert not music.looks_like_music({"artist": "A", "genre": "Podcast"}, ".mp3")
    assert music.line_of({"title": "T", "artist": "A", "duration": 125}) == "title: T; artist: A; duration: 2:05"


def test_real_ocr_if_models():
    if not U.have_models("ocr"):
        pytest.skip("ocr models")
    pytest.importorskip("PIL")
    d = tmp()
    os.environ.setdefault("ARCHIVE_MODELS_DIR", str(U.MODELS))
    U.G.text_image(d / "t.png", ["Ödev: Çocuğun şiir ödevi yazıldı.", "Meeting moved to room B12."])
    ex = ocr.extract_image(d / "t.png")
    t = ex.segments[0].text
    assert "Meeting moved to room B12" in t and "şiir" in t and "Çocuğun" in t
