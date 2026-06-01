"""FAISS-backed vector store with local persistence.

* Index type: ``IndexFlatL2`` — exact L2 nearest-neighbour search.
  For typical assignment PDFs (hundreds–thousands of chunks) the
  exact index is fast, deterministic, and removes any tuning burden.
* Persistence: index → ``storage/faiss.index``,
  metadata → ``storage/metadata.pkl``.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import faiss
import numpy as np

from .config import EMBEDDING_DIM, FAISS_INDEX_PATH, METADATA_PATH

logger = logging.getLogger(__name__)


class VectorStore:
    """Thin wrapper around a FAISS ``IndexFlatL2`` index."""

    def __init__(self) -> None:
        self.index: Optional[faiss.Index] = None
        self.metadata: List[dict] = []

    # ------------------------------------------------------------------
    # Build / persist
    # ------------------------------------------------------------------
    def create_index(self, embeddings: np.ndarray, metadata: List[dict]) -> None:
        """Build a fresh index from embeddings + parallel metadata."""
        if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIM:
            raise ValueError(
                f"Expected embeddings of shape (n, {EMBEDDING_DIM}), got {embeddings.shape}"
            )
        if len(metadata) != embeddings.shape[0]:
            raise ValueError("metadata length must match embeddings rows")

        index = faiss.IndexFlatL2(EMBEDDING_DIM)
        index.add(embeddings.astype("float32"))
        self.index = index
        self.metadata = list(metadata)
        logger.info("Created FAISS index with %d vectors", index.ntotal)

    def save(
        self,
        index_path: Path = FAISS_INDEX_PATH,
        metadata_path: Path = METADATA_PATH,
    ) -> None:
        """Persist index + metadata to disk."""
        if self.index is None:
            raise RuntimeError("No index to save. Call create_index first.")
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        with open(metadata_path, "wb") as fh:
            pickle.dump(self.metadata, fh)
        logger.info("Saved index → %s (%d vectors)", index_path, self.index.ntotal)

    def load(
        self,
        index_path: Path = FAISS_INDEX_PATH,
        metadata_path: Path = METADATA_PATH,
    ) -> bool:
        """Load index + metadata if both files exist. Returns True on success."""
        if not index_path.exists() or not metadata_path.exists():
            logger.info("No persisted index found at %s", index_path)
            return False
        self.index = faiss.read_index(str(index_path))
        with open(metadata_path, "rb") as fh:
            self.metadata = pickle.load(fh)
        logger.info("Loaded FAISS index with %d vectors", self.index.ntotal)
        return True

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[dict, float]]:
        """Return up to ``top_k`` ``(metadata, distance)`` pairs."""
        if self.index is None or self.index.ntotal == 0:
            raise RuntimeError("Index is empty. Process a PDF first.")
        if query_embedding.ndim == 1:
            query_embedding = query_embedding[None, :]
        distances, indices = self.index.search(query_embedding.astype("float32"), top_k)

        hits: List[Tuple[dict, float]] = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx == -1:
                continue
            hits.append((self.metadata[int(idx)], float(dist)))
        return hits

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.index = None
        self.metadata = []
        for path in (FAISS_INDEX_PATH, METADATA_PATH):
            if path.exists():
                path.unlink()
        logger.info("Vector store reset")
