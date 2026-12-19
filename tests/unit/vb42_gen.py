"""Generators of small test files (PDF, DOCX, text images) used by the vB4.2 tests and scripts."""
import zipfile
from pathlib import Path


def make_pdf(path, pages):
    """A minimal PDF, one text line block per page (Helvetica, WinAnsi: Turkish letters are mapped)."""
    def esc(s):
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    objs = []
    n_pages = len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n_pages))
    objs.append("<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>")
    for i, text in enumerate(pages):
        content = "BT /F1 12 Tf 50 750 Td 14 TL " + " ".join(f"({esc(l)}) Tj T*" for l in text.split("\n")) + " ET"
        content = content.encode("cp1254", "replace").decode("latin-1")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + 2 * i} 0 R /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >> >> >> >>")
        objs.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream")
    out = b"%PDF-1.4\n"
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode("latin-1")
    x = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for o in offs:
        out += f"{o:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n".encode()
    Path(path).write_bytes(out)


def make_docx(path, paragraphs, table=None, header=None, footnote=None):
    W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    def para(t):
        t = t.replace("&", "&amp;").replace("<", "&lt;")
        return f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>"
    body = "".join(para(p) for p in paragraphs)
    if table:
        body += "<w:tbl>" + "".join("<w:tr>" + "".join(f"<w:tc>{para(c)}</w:tc>" for c in row) + "</w:tr>" for row in table) + "</w:tbl>"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        z.writestr("word/document.xml", f'<?xml version="1.0" encoding="UTF-8"?><w:document {W}><w:body>{body}</w:body></w:document>')
        if header:
            z.writestr("word/header1.xml", f'<?xml version="1.0"?><w:hdr {W}>{para(header)}</w:hdr>')
        if footnote:
            z.writestr("word/footnotes.xml", f'<?xml version="1.0"?><w:footnotes {W}>{para(footnote)}</w:footnotes>')


def text_image(path, lines, size=32, bg="white", fg="black", angle=0, width=1000):
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    im = Image.new("RGB", (width, 40 + int(size * 1.9) * len(lines)), bg)
    d = ImageDraw.Draw(im)
    for k, l in enumerate(lines):
        d.text((20, 20 + k * int(size * 1.9)), l, fill=fg, font=f)
    if angle:
        im = im.rotate(angle, expand=True, fillcolor=bg)
    im.save(path)
