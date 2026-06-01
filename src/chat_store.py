"""Persist chat history to disk as JSON (mirrors VectorStore persistence)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List

from .config import CHAT_HISTORY_PATH

logger = logging.getLogger(__name__)


def save_history(messages: List[dict], path: Path = CHAT_HISTORY_PATH) -> None:
    """Write the full message list to disk. Best-effort: never crash the app."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(messages, fh, ensure_ascii=False, indent=2)
        logger.info("Saved %d chat messages → %s", len(messages), path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not save chat history: %s", exc)


def load_history(path: Path = CHAT_HISTORY_PATH) -> List[dict]:
    """Load saved messages if the file exists; otherwise return an empty list."""
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            logger.info("Loaded %d chat messages from %s", len(data), path)
            return data
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load chat history: %s", exc)
    return []


def clear_history(path: Path = CHAT_HISTORY_PATH) -> None:
    """Delete the persisted history file."""
    try:
        path.unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not clear chat history: %s", exc)
