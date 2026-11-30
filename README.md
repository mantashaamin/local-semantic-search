# Local Hybrid Search Engine (v2)

An offline, zero-API-key hybrid document search engine built in Python for Apple Silicon Mac M4. It combines dense vector embeddings (Ollama `nomic-embed-text`) with sparse Okapi BM25 keyword scoring via Reciprocal Rank Fusion (RRF) and persists indexes locally to disk.

---

## Why I Built This
Pure keyword search fails when queries use different words than the source document, while pure vector search struggles with exact technical acronyms (such as `KV`, `TTFT`, or `M4`). This project solves both problems locally without external vector databases or cloud APIs.

---

## Key Features
- **Hybrid Retrieval (Cosine + BM25 RRF):** Fuses semantic similarity with exact lexical matching so both conceptual queries and exact technical terms rank accurately.
- **Sliding-Window Document Chunker:** Splits `.txt` and `.md` files into overlapping, word-boundary-aligned chunks with source tracking.
- **Disk Persistence (`index.json`):** Serializes embeddings to disk for sub-2ms warm reloads across sessions.
- **Zero Third-Party Dependencies:** Built purely with Python's standard library (`math`, `json`, `re`, `urllib`, `collections`).
- **Live Telemetry:** Reports ingestion throughput (`chunks/sec`) and retrieval latency (`ms`) on every operation.

---

## Project Structure

```text
local-semantic-search/
├── embeddings.py      # Local Ollama HTTP client for 768-dim text vectorization
├── chunker.py         # Word-boundary sliding-window text splitter
├── store.py           # Persistent vector store, Cosine Similarity, BM25 & RRF fusion
├── main.py            # Interactive CLI with ingestion, search modes & telemetry
├── requirements.txt   # Zero external dependencies required
├── DESIGN_DOC.md      # Mathematical formulas, architecture & M4 benchmarks
└── .gitignore         # Excludes venv/, cache, and local index.json files
```

---

## Mac M4 Setup & Quickstart

1. **Prerequisites:** Install [Ollama](https://ollama.com) and ensure the background service is running.
2. **Pull the Embedding Model:**
   ```bash
   ollama pull nomic-embed-text
   ```
3. **Clone & Activate Environment:**
   ```bash
   git clone [https://github.com/mantashaamin/local-semantic-search.git](https://github.com/mantashaamin/local-semantic-search.git)
   cd local-semantic-search
   python3 -m venv venv
   source venv/bin/activate
   ```
4. **Run the Hybrid Search CLI:**
   ```bash
   python3 main.py
   ```

---

## CLI Commands

- `/ingest <filepath>` — Chunks, embeds, and saves a `.txt` or `.md` file to `index.json`.
- `/add <text>` — Embeds and persists a single note.
- `/search <query>` — Runs hybrid search (Cosine Similarity + BM25 via RRF).
- `/semantic <query>` — Runs pure vector search (Cosine Similarity only).
- `/keyword <query>` — Runs pure lexical search (Okapi BM25 only).
- `/stats` — Displays total indexed chunks, source files, and disk footprint.
- `/clear` — Wipes memory and deletes `index.json`.
- `exit` — Quits the application.

---

## Mac M4 Benchmark Results

```text
> /ingest README.md
[Ingest] Sliced 'README.md' into 10 chunks. Embedding...
[Done] Added 10 chunks in 0.36s (27.48 chunks/s) -> saved to index.json

> /search Reciprocal Rank Fusion
[HYBRID SEARCH | 37.59 ms | Top 3 matches]

1. Score=0.0328 (Cosine=0.6574 | BM25=10.4427) [architecture.md #0]
     Hybrid retrieval merges dense vector cosine similarity with sparse BM25 keyword scores using Reciprocal Rank Fusion.
```