"""Central configuration for the PDF Chat RAG application."""
from __future__ import annotations

import logging
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent.parent
STORAGE_DIR: Path = BASE_DIR / "storage"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

FAISS_INDEX_PATH: Path = STORAGE_DIR / "faiss.index"
METADATA_PATH: Path = STORAGE_DIR / "metadata.pkl"
# Persisted chat history (same storage dir as the FAISS index/metadata)
CHAT_HISTORY_PATH = FAISS_INDEX_PATH.parent / "chat_history.json"

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE: int = 800            # characters per chunk
CHUNK_OVERLAP: int = 150         # overlap improves recall across boundaries

# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM: int = 384         # all-MiniLM-L6-v2 outputs 384-dim vectors

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K: int = 5

# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
LLM_MODEL_NAME: str = "google/flan-t5-base"
MAX_NEW_TOKENS: int = 256
MAX_INPUT_TOKENS: int = 1024
NUM_BEAMS: int = 4

# ---------------------------------------------------------------------------
# Conversation
# ---------------------------------------------------------------------------
MAX_HISTORY_TURNS: int = 4       # number of prior user/assistant pairs to include

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: str = os.environ.get("PDFCHAT_LOG_LEVEL", "INFO")


def configure_logging() -> None:
    """Configure root logger once per process."""
    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
