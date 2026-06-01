# PDF Chat — Local RAG

A fully local, production-style Retrieval-Augmented Generation app that lets
you chat with any PDF. No external APIs, no databases, no Docker.

## Overview

Upload a PDF → the app extracts text per page → chunks it → embeds it with
MiniLM → stores vectors in FAISS → retrieves the top-5 chunks for every
question → answers with `google/flan-t5-base`, **citing the source pages**.

## Architecture

```
PDF Upload
    │
    ▼
PyPDF extraction (per-page)
    │
    ▼
Chunking (800 chars, 150 overlap)
    │
    ▼
Embeddings: all-MiniLM-L6-v2 (384-dim)
    │
    ▼
FAISS IndexFlatL2 (persisted in storage/)
    │
    ▼
Retriever (Top-K = 5)
    │
    ▼
RAG prompt + chat history → flan-t5-base
    │
    ▼
Answer + [Page N] citations
```

## Project Structure

```
project/
├── app.py                 # Streamlit UI
├── requirements.txt
├── README.md
├── evaluation.md
├── storage/               # FAISS index + metadata (generated)
└── src/
    ├── pdf_processor.py
    ├── chunking.py
    ├── embeddings.py
    ├── vector_store.py
    ├── retriever.py
    ├── rag_chain.py
    ├── prompts.py
    ├── config.py
    └── utils.py
    └── chat_store.py

```

## Chunking Strategy

Character-window with overlap: `CHUNK_SIZE = 800`, `CHUNK_OVERLAP = 150`.
Overlap bridges sentence boundaries so answers spanning two windows are
still captured in at least one chunk, which materially lifts recall.
Each chunk keeps its source page number and a deterministic content-hashed
`chunk_id`.

## Embedding Model

`sentence-transformers/all-MiniLM-L6-v2` — 384-dim, fast on CPU, strong
quality/cost trade-off. Wrapped in a thread-safe lazy-loaded singleton.

## Vector Store

FAISS `IndexFlatL2` (exact search). Persisted to:

* `storage/faiss.index`
* `storage/metadata.pkl`

Exact search is the right default at assignment scale (≤ tens of thousands
of chunks) — deterministic, zero tuning, sub-millisecond queries.

## Retrieval Strategy

Dense Top-K (K = 5). The query is embedded with the same MiniLM model, then
matched against FAISS by L2 distance. K = 5 balances recall (the gold chunk
is rarely rank-1) against context size (the LLM stays focused, latency stays
low).

## Conversation History

Stored in `st.session_state.messages`. The last `MAX_HISTORY_TURNS = 4`
user/assistant pairs are appended to the prompt so the model can resolve
follow-ups like “explain that in simple terms.” A **Clear chat** button
resets it without touching the index.

## Citation Design

Retrieved chunks are tagged `[Page N]` in the context block, the prompt
instructs the model to cite inline, and the UI renders an expandable
**Sources** panel under every answer with page number, similarity score,
and a snippet of the original text.

## Setup

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

> The first run downloads two Hugging Face models
> (`all-MiniLM-L6-v2` ≈ 90 MB and `flan-t5-base` ≈ 900 MB) into the
> Hugging Face cache. Subsequent runs are fully offline.

## Known Limitations

* Scanned/image-only PDFs are not OCR’d — only text-extractable PDFs work.
* `flan-t5-base` is a small model; answers are concise but may miss nuance
  on complex multi-hop questions.
* `IndexFlatL2` is exact but linear — for very large corpora swap in
  `IndexIVFFlat` or `IndexHNSWFlat`.
* CPU inference: first answer can take several seconds while the model
  warms up.
