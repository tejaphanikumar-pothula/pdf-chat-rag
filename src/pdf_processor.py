"""PDF text extraction using PyPDF.

Each page becomes a dict ``{"page": int, "text": str}``. Empty or
unreadable pages are skipped, never crashing the pipeline.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Union

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .utils import clean_text

logger = logging.getLogger(__name__)

PdfSource = Union[str, Path, "os.PathLike", bytes, "io.BufferedReader"]


def extract_pdf_text(source: PdfSource) -> List[dict]:
    """Extract text from a PDF, page-by-page.

    Args:
        source: A file path, file-like object, or bytes buffer.

    Returns:
        A list of ``{"page": <1-based-page>, "text": <cleaned-text>}`` dicts.
        Empty pages are omitted.

    Raises:
        ValueError: if the PDF is empty/corrupted and no text can be read.
    """
    try:
        reader = PdfReader(source)
    except PdfReadError as exc:
        logger.exception("Failed to open PDF")
        raise ValueError(f"Could not read PDF: {exc}") from exc

    if not reader.pages:
        raise ValueError("PDF contains no pages.")

    pages: List[dict] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception as exc:  # pypdf can raise many low-level errors
            logger.warning("Page %d extraction failed: %s", index, exc)
            continue

        text = clean_text(raw)
        if not text:
            logger.debug("Skipping empty page %d", index)
            continue

        pages.append({"page": index, "text": text})

    if not pages:
        raise ValueError(
            "No extractable text found in PDF (it may be scanned or image-only)."
        )

    logger.info("Extracted text from %d pages", len(pages))
    return pages
