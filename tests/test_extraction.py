"""Tests for text extraction from .pdf and .txt uploads."""


import pytest

from app.ingestion.extract import extract_text


def make_sample_pdf(text: str) -> bytes:
    """Build a minimal valid one-page PDF containing ``text``.

    Written by hand (with a correct xref table) so the test does not need
    reportlab or any other PDF-writing dependency.
    """
    escaped = (
        text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    )
    content = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{index} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode()
    return bytes(out)


def test_extract_txt():
    text = extract_text("notes.txt", b"PalmMind builds RAG pipelines.\nSecond line.")
    assert "PalmMind builds RAG pipelines." in text
    assert "Second line." in text


def test_extract_pdf():
    pdf = make_sample_pdf("PalmMind interview guide for candidates.")
    text = extract_text("guide.pdf", pdf)
    assert "PalmMind interview guide for candidates." in text


def test_extract_rejects_unsupported_extension():
    with pytest.raises(ValueError, match="unsupported file type"):
        extract_text("photo.png", b"\x89PNG...")


def test_extract_rejects_empty_file():
    with pytest.raises(ValueError, match="empty"):
        extract_text("empty.txt", b"")
    with pytest.raises(ValueError, match="no extractable text"):
        extract_text("blank.txt", b"   \n  ")
