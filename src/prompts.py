"""Prompt templates for the RAG chain."""
from __future__ import annotations

from typing import List

NO_ANSWER_TEXT = "I could not find this information in the uploaded document."

SYSTEM_RULES = (
    "You are a document question-answering assistant.\n"
    "Rules you must follow:\n"
    "1. Use ONLY the information in the provided context.\n"
    "2. Never use outside knowledge and never speculate.\n"
    "3. If the answer cannot be found in the context, reply EXACTLY:\n"
    f'   "{NO_ANSWER_TEXT}"\n'
    "4. Cite supporting page numbers inline as [Page N].\n"
    "5. Be concise and factual.\n"
)

RAG_PROMPT_TEMPLATE = """{system_rules}
{history_block}Context:
{context}

Question: {question}
Answer:"""


def format_history(history: List[dict]) -> str:
    """Render recent chat turns for follow-up grounding."""
    if not history:
        return ""
    lines = ["Conversation so far:"]
    for turn in history:
        role = "User" if turn["role"] == "user" else "Assistant"
        lines.append(f"{role}: {turn['content']}")
    return "\n".join(lines) + "\n\n"


def build_prompt(question: str, context: str, history: List[dict] | None = None) -> str:
    """Assemble the final prompt fed to the LLM."""
    return RAG_PROMPT_TEMPLATE.format(
        system_rules=SYSTEM_RULES,
        history_block=format_history(history or []),
        context=context,
        question=question.strip(),
    )
