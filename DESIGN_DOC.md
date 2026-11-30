# Documents your architectural decisions, embedding dimension specs, and retrieval benchmarks.

# Design Document: Local Hybrid Search Engine (v2)

## Overview
An offline, zero-API-key hybrid retrieval engine built in Python and optimized for Apple Silicon Mac M4. It combines dense vector search (Cosine Similarity via Ollama) with sparse lexical search (Okapi BM25) using Reciprocal Rank Fusion (RRF), backed by JSON disk persistence.

---

## Architecture & Data Flow

1. **Document Ingestion (`/ingest <filepath>`)**:
   - `chunker.py` reads `.txt` or `.md` files and slices text into 350-character windows with a 75-character sliding overlap, snapping to word boundaries.
   - `embeddings.py` sends each chunk via HTTP POST to local Ollama (`nomic-embed-text`), returning 768-dimensional dense vectors.
   - `store.py` stores chunks, source metadata, and vectors in memory and flushes to `index.json`.

2. **Hybrid Retrieval (`/search <query>`)**:
   - **Dense Branch:** Embeds the query and computes Cosine Similarity across all stored vectors:
     $$\text{Cosine Similarity}(A, B) = \frac{A \cdot B}{\|A\| \|B\|}$$
   - **Sparse Branch:** Tokenizes text and computes Okapi BM25 scores ($k_1 = 1.5, b = 0.75$) to boost rare exact terms (e.g., `KV`, `TTFT`, `M4`).
   - **Rank Fusion:** Combines both ranked lists using Reciprocal Rank Fusion ($k = 60$):
     $$\text{RRF}(d) = \frac{1}{60 + \text{rank}_{\text{cosine}}(d)} + \frac{1}{60 + \text{rank}_{\text{bm25}}(d)}$$

---

## Technical Specifications

| Component | Implementation | Rationale |
| :--- | :--- | :--- |
| **Embedding Model** | `nomic-embed-text` (768-dim) | Runs locally on Mac M4 with low latency and zero external API dependency. |
| **Chunking Strategy** | 350 chars, 75-char overlap | Preserves semantic focus per chunk while preventing context loss across boundaries. |
| **Lexical Scorer** | Okapi BM25 (Pure Python) | Eliminates vector blind spots on exact acronyms, error codes, and proper nouns. |
| **Fusion Algorithm** | Reciprocal Rank Fusion (RRF) | Merges unbounded BM25 scores with bounded cosine scores without manual weight tuning. |
| **Persistence** | `index.json` | Eliminates redundant cold-start embedding compute across sessions. |

---

## Mac M4 Benchmarks

| Operation | Measured Performance |
| :--- | :--- |
| **Warm Batch Ingestion** | `27.48 chunks/sec` (`0.36s` for 10 chunks) |
| **Cold Index Reload (`index.json`)** | `1.28 ms` (21 chunks / `430.34 KB`) |
| **Pure Keyword Search (BM25)** | `0.92 ms` |
| **Pure Semantic Search (Cosine)** | `32.05 ms` |
| **Hybrid Search (Cosine + BM25 RRF)** | `37.59 ms` |