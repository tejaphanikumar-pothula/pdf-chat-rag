"""Shared utility helpers."""
from __future__ import annotations

import hashlib
import logging
import re
from typing import Iterable

logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving sentence boundaries."""
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def make_chunk_id(page: int, index: int, text: str) -> str:
    """Deterministic, content-addressed chunk id."""
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()[:8]
    return f"p{page}-c{index}-{digest}"


def truncate(text: str, limit: int = 240) -> str:
    """Return text truncated to ``limit`` characters with an ellipsis."""
    text = text.strip().replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def flatten(seqs: Iterable[Iterable]) -> list:
    return [item for seq in seqs for item in seq]
