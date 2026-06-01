"""Top-K dense retrieval.

Strategy
--------
We embed the user query with the *same* MiniLM model used for documents
and run an L2 nearest-neighbour search over the FAISS index. Top-K (K=5)
is a pragmatic sweet spot: large enough to surface the relevant span
even when the best chunk isn't rank-1, small enough to keep the LLM
context tight and reduce distraction.

The raw L2 distance is converted to a bounded ``score`` in [0, 1] via
``1 / (1 + dist)`` purely for display — ranking is unaffected.
"""
from __future__ import annotations

import logging
from typing import List

from .config import TOP_K
from .embeddings import EmbeddingService
from .vector_store import VectorStore

logger = logging.getLogger(__name__)


class Retriever:
    """Combines the embedding service and FAISS store."""

    def __init__(self, store: VectorStore, embedder: EmbeddingService) -> None:
        self.store = store
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[dict]:
        """Return ``top_k`` chunks most similar to ``query``."""
        query = (query or "").strip()
        if not query:
            raise ValueError("Query must be a non-empty string.")

        embedding = self.embedder.embed_query(query)
        hits = self.store.search(embedding, top_k=top_k)

        results: List[dict] = []
        for meta, dist in hits:
            results.append(
                {
                    "page": meta["page"],
                    "text": meta["text"],
                    "score": round(1.0 / (1.0 + dist), 4),
                }
            )

        logger.info("Retrieved %d chunks for query: %r", len(results), query[:60])
        return results
