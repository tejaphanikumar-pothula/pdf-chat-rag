"""Local RAG chain powered by Hugging Face Transformers (flan-t5-base)."""
from __future__ import annotations

import logging
import threading
from typing import List, Optional, Tuple

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .config import (
    LLM_MODEL_NAME,
    MAX_HISTORY_TURNS,
    MAX_INPUT_TOKENS,
    MAX_NEW_TOKENS,
    NUM_BEAMS,
)
from .prompts import NO_ANSWER_TEXT, build_prompt
from .utils import truncate

logger = logging.getLogger(__name__)


class LocalLLM:
    """Lazy-loaded singleton for the flan-t5-base seq2seq model."""

    _instance: Optional["LocalLLM"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "LocalLLM":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._tokenizer = None
                    cls._instance._model = None
        return cls._instance

    # ------------------------------------------------------------------
    def load_model(self) -> None:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    logger.info("Loading LLM %s", LLM_MODEL_NAME)
                    self._tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
                    self._model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL_NAME)
                    self._model.eval()
                    logger.info("LLM ready")

    # ------------------------------------------------------------------
    def generate(self, prompt: str) -> str:
        self.load_model()
        assert self._tokenizer is not None and self._model is not None
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
        )
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=NUM_BEAMS,
                do_sample=False,           # deterministic, factual answers
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
        return self._tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Pipeline helpers
# ---------------------------------------------------------------------------
def build_context(chunks: List[dict]) -> str:
    """Concatenate retrieved chunks into a citation-tagged context block."""
    parts = []
    for chunk in chunks:
        parts.append(f"[Page {chunk['page']}]\n{chunk['text'].strip()}")
    return "\n\n---\n\n".join(parts)


def _trim_history(history: List[dict]) -> List[dict]:
    """Keep only the most recent ``MAX_HISTORY_TURNS`` user/assistant pairs."""
    if not history:
        return []
    return history[-(MAX_HISTORY_TURNS * 2):]


def generate_answer(
    query: str,
    retrieved_chunks: List[dict],
    chat_history: Optional[List[dict]] = None,
) -> Tuple[str, List[dict]]:
    """Run the RAG step and return ``(answer, citations)``."""
    if not retrieved_chunks:
        return NO_ANSWER_TEXT, []

    context = build_context(retrieved_chunks)
    prompt = build_prompt(query, context, _trim_history(chat_history or []))

    llm = LocalLLM()
    try:
        answer = llm.generate(prompt)
    except Exception as exc:  # noqa: BLE001
        logger.exception("LLM generation failed")
        return f"Generation error: {exc}", []

    if not answer:
        answer = NO_ANSWER_TEXT

    citations = [
        {"page": c["page"], "snippet": truncate(c["text"]), "score": c["score"]}
        for c in retrieved_chunks
    ]
    return answer, citations




def condense_question(query: str, chat_history: Optional[List[dict]]) -> str:
    """Rewrite a follow-up into a standalone question for retrieval."""
    if not chat_history:
        return query
    history = _trim_history(chat_history)
    convo = "\n".join(
        f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content']}"
        for t in history
    )
    prompt = (
        "Given the conversation and a follow-up question, rewrite the follow-up "
        "as a standalone question that includes all needed context. "
        "Return only the rewritten question.\n\n"
        f"{convo}\nFollow-up: {query}\nStandalone question:"
    )
    try:
        rewritten = LocalLLM().generate(prompt).strip()
        return rewritten or query
    except Exception:  # noqa: BLE001
        return query
def run_rag(
    query: str,
    retriever,
    chat_history: Optional[List[dict]] = None,
) -> dict:
    """End-to-end: retrieve → answer → citations."""
    query = (query or "").strip()
    if not query:
        raise ValueError("Question cannot be empty.")
    # search_query = condense_question(query,chat_history)
    chunks = retriever.retrieve(query)
    answer, citations = generate_answer(query, chunks, chat_history)
    return {"answer": answer, "citations": citations, "retrieved": chunks}