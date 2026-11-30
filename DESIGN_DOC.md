# Documents your architectural decisions, embedding dimension specs, and retrieval benchmarks.

# Design Document: Local Semantic Search & Recommender

## Overview
A 100% offline, zero-API-key semantic search and recommendation engine built in Python. It vectorizes text chunks locally using Ollama and performs in-memory similarity matching using cosine similarity.

---

## Architecture & Data Flow

1. **Ingestion (`/add`)**:
   - Raw text is passed to `embeddings.py`.
   - Sent via HTTP POST to the local Ollama server running `nomic-embed-text`.
   - Returns a 768-dimensional dense float vector.
   - Stored in-memory in `VectorStore` alongside the raw string.

2. **Retrieval (`/search`)**:
   - Query text is vectorized on-the-fly into a 768-dimensional vector.
   - `VectorStore` iterates through stored documents, computing **cosine similarity** between the query vector and each document vector.
   - Results are sorted in descending order by score and the top $k$ matches are returned.

---

## Technical Specifications

| Component | Technology / Choice | Rationale |
| :--- | :--- | :--- |
| **Embedding Model** | `nomic-embed-text` via Ollama | Lightweight, highly efficient on Apple Silicon, excellent retrieval performance for size. |
| **Vector Dimension** | 768 floats | Standard dense representation capturing deep semantic meaning. |
| **Similarity Metric** | Cosine Similarity | Measures the cosine of the angle between two vectors, focusing on semantic direction rather than magnitude. |
| **Storage Layer** | In-memory Python List/Dict | Zero external database dependencies; lightning-fast for small-to-medium personal knowledge bases. |
| **Dependencies** | Python Standard Library (`urllib`, `json`, `math`) | Keeps the project lightweight, portable, and transparent. |

---

## Mathematical Formula: Cosine Similarity
$$\text{Similarity}(A, B) = \cos(\theta) = \frac{A \cdot B}{\|A\| \|B\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}}$$

- **Score Range:** $[-1.0, 1.0]$. For normalized text embeddings, scores typically land between $0.0$ (completely unrelated) and $1.0$ (identical meaning).