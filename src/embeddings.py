"""Sentence-Transformers embedding wrapper (singleton, lazy-loaded).

Model: ``sentence-transformers/all-MiniLM-L6-v2``
Output: 384-dimensional float32 vectors, suitable for FAISS IndexFlatL2.
"""
from __future__ import annotations

import logging
import threading
from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import EMBEDDING_DIM, EMBEDDING_MODEL_NAME

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Thread-safe singleton around a SentenceTransformer model."""

    _instance: Optional["EmbeddingService"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "EmbeddingService":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._model = None
        return cls._instance

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def load_model(self) -> SentenceTransformer:
        """Load the model on first access; cached thereafter."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    logger.info("Loading embedding model %s", EMBEDDING_MODEL_NAME)
                    self._model = SentenceTransformer(EMBEDDING_MODEL_NAME)
                    logger.info("Embedding model ready (dim=%d)", EMBEDDING_DIM)
        return self._model

    def embed_documents(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Embed a batch of documents. Returns ``(n, 384)`` float32 array."""
        if not texts:
            return np.zeros((0, EMBEDDING_DIM), dtype="float32")
        model = self.load_model()
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        return vectors.astype("float32")

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query. Returns ``(1, 384)`` float32 array."""
        return self.embed_documents([query])
