"""Character-window chunking with overlap.

Why these numbers?
------------------
* ``CHUNK_SIZE = 800`` characters keeps each chunk well under the
  embedding model's 256-token window while still carrying enough
  context for the LLM.
* ``CHUNK_OVERLAP = 150`` characters bridges sentence boundaries:
  if the answer straddles two windows, at least one chunk will
  contain the full phrase. This consistently lifts retrieval recall
  for short factual questions without ballooning the index.
"""
from __future__ import annotations

import logging
from typing import List

from .config import CHUNK_OVERLAP, CHUNK_SIZE
from .utils import make_chunk_id

logger = logging.getLogger(__name__)


def _split_with_overlap(text: str, size: int, overlap: int) -> List[str]:
    """Sliding window over ``text`` honouring ``size`` and ``overlap``."""
    if size <= 0:
        raise ValueError("size must be > 0")
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    if len(text) <= size:
        return [text]

    step = size - overlap
    return [text[i : i + size] for i in range(0, len(text), step) if text[i : i + size]]


def chunk_pages(
    pages: List[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[dict]:
    """Chunk per-page text while preserving page metadata.

    Args:
        pages: Output of :func:`extract_pdf_text`.
        chunk_size: Target chunk length (characters).
        chunk_overlap: Overlap between adjacent chunks (characters).

    Returns:
        List of ``{"chunk_id": str, "page": int, "text": str}``.
    """
    chunks: List[dict] = []
    for entry in pages:
        page = entry["page"]
        for idx, piece in enumerate(_split_with_overlap(entry["text"], chunk_size, chunk_overlap)):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(
                {
                    "chunk_id": make_chunk_id(page, idx, piece),
                    "page": page,
                    "text": piece,
                }
            )

    logger.info("Built %d chunks from %d pages", len(chunks), len(pages))
    return chunks
