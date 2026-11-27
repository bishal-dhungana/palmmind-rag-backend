"""Text extraction from uploaded files.

Supported formats (per the task): ``.pdf`` and ``.txt``. Anything else is
rejected with a clear error, and so is an empty file -- an empty document
would produce zero chunks and nothing to search.
"""

from __future__ import annotations

import io

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def extract_text(filename: str, data: bytes) -> str:
    """Extract plain text from an uploaded file's bytes.

    Args:
        filename: The original file name; its extension picks the extractor.
        data: The raw uploaded bytes.

    Returns:
        The extracted text, stripped of leading/trailing whitespace.

    Raises:
        ValueError: For an unsupported extension or an empty result.
    """
    if not data:
        raise ValueError("uploaded file is empty")
    lowered = filename.lower()
    if lowered.endswith(".pdf"):
        return _extract_pdf(data)
    if lowered.endswith(".txt"):
        return _extract_txt(data)
    raise ValueError(
        f"unsupported file type: {filename!r} (only .pdf and .txt are accepted)"
    )


def _extract_pdf(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    text = "\n".join(pages).strip()
    if not text:
        raise ValueError("no extractable text found in the PDF")
    return text


def _extract_txt(data: bytes) -> str:
    text = data.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError("no extractable text found in the .txt file")
    return text
