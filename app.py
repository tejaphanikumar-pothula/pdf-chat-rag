"""Streamlit UI for the local PDF Chat (RAG) application."""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import streamlit as st

from src.chunking import chunk_pages
from src.config import TOP_K, configure_logging
from src.embeddings import EmbeddingService
from src.pdf_processor import extract_pdf_text
from src.rag_chain import run_rag
from src.retriever import Retriever
from src.vector_store import VectorStore

from src.chat_store import save_history, load_history, clear_history

configure_logging()
logger = logging.getLogger("app")

st.set_page_config(
    page_title="PDF Chat — Local RAG",
    page_icon="📄",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session state bootstrap
# ---------------------------------------------------------------------------
def _init_state() -> None:
    ss = st.session_state
    if "messages" not in ss:
        ss.messages = load_history()   # was: ss.messages = []
    if "vector_store" not in ss:
        ss.vector_store = VectorStore()
        # Try to restore a previous session
        ss.vector_store.load()
    if "embedder" not in ss:
        ss.embedder = EmbeddingService()
    if "retriever" not in ss:
        ss.retriever = Retriever(ss.vector_store, ss.embedder)
    if "doc_name" not in ss:
        ss.doc_name = None
    if "indexed" not in ss:
        ss.indexed = ss.vector_store.index is not None


_init_state()


# ---------------------------------------------------------------------------
# Sidebar — upload + controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📄 PDF Chat")
    st.caption("100% local RAG · MiniLM · FAISS · flan-t5-base")

    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])

    process_clicked = st.button(
        "Process PDF",
        type="primary",
        use_container_width=True,
        disabled=uploaded is None,
    )

    if process_clicked and uploaded is not None:
        try:
            with st.status("Processing PDF…", expanded=True) as status:
                # 1. Save to temp file (PyPDF accepts file-like objects too,
                #    but writing to disk lets us reopen safely for large files)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = Path(tmp.name)

                st.write("Extracting text…")
                pages = extract_pdf_text(tmp_path)

                st.write(f"Chunking {len(pages)} pages…")
                chunks = chunk_pages(pages)
                if not chunks:
                    raise ValueError("No chunks produced — PDF may be empty.")

                st.write(f"Embedding {len(chunks)} chunks…")
                vectors = st.session_state.embedder.embed_documents(
                    [c["text"] for c in chunks]
                )

                st.write("Indexing with FAISS…")
                st.session_state.vector_store.create_index(vectors, chunks)
                st.session_state.vector_store.save()

                st.session_state.doc_name = uploaded.name
                st.session_state.indexed = True
                st.session_state.messages = []  # fresh chat per new doc
                clear_history()
                status.update(label="Ready to chat ✅", state="complete")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Processing failed")
            st.error(f"Could not process PDF: {exc}")

    st.divider()
    st.markdown(
        f"**Status:** {'✅ Indexed' if st.session_state.indexed else '⚪ No document'}"
    )
    if st.session_state.doc_name:
        st.markdown(f"**Document:** `{st.session_state.doc_name}`")

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        clear_history()
        st.rerun()

    if st.button("Reset index", use_container_width=True):
        st.session_state.vector_store.reset()
        st.session_state.indexed = False
        st.session_state.doc_name = None
        st.session_state.messages = []
        clear_history()
        st.rerun()


# ---------------------------------------------------------------------------
# Main — chat
# ---------------------------------------------------------------------------
st.title("Chat with your PDF")
st.caption(
    "Answers are grounded in the uploaded document. "
    f"Top-{TOP_K} chunks are retrieved per question; citations link back to page numbers."
)

if not st.session_state.indexed:
    st.info("Upload a PDF and click **Process PDF** to start.")
else:
    # Render history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("citations"):
                with st.expander("Sources"):
                    for cite in msg["citations"]:
                        st.markdown(
                            f"**[Page {cite['page']}]** _(score {cite['score']})_  \n"
                            f"> {cite['snippet']}"
                        )

    prompt = st.chat_input("Ask a question about the document…")
    if prompt:
        prompt = prompt.strip()
        if not prompt:
            st.warning("Please enter a question.")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    try:
                        result = run_rag(
                            query=prompt,
                            retriever=st.session_state.retriever,
                            chat_history=st.session_state.messages[:-1],
                        )
                        answer = result["answer"]
                        citations = result["citations"]
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("RAG failed")
                        answer = f"Sorry — something went wrong: {exc}"
                        citations = []

                st.markdown(answer)
                if citations:
                    with st.expander("Sources"):
                        for cite in citations:
                            st.markdown(
                                f"**[Page {cite['page']}]** _(score {cite['score']})_  \n"
                                f"> {cite['snippet']}"
                            )
            
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "citations": citations}
            )
            save_history(st.session_state.messages)
