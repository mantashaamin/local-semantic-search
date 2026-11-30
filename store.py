# Manages document chunks, stores vector embeddings in memory, and computes cosine similarity for fast vector retrieval.

import json
import math
import os
import re
import time
from collections import Counter
from embeddings import get_embedding

DEFAULT_INDEX_PATH = "index.json"


def _tokenize(text: str) -> list[str]:
    """Lowercases and extracts alphanumeric tokens for BM25 keyword matching."""
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridVectorStore:
    """
    Persistent hybrid search store combining dense Cosine Similarity
    with sparse BM25 keyword scoring via Reciprocal Rank Fusion (RRF).
    """

    def __init__(self, index_path: str = DEFAULT_INDEX_PATH):
        self.index_path = index_path
        self.store: list[dict] = []
        self.load()

    def load(self) -> float:
        """Loads persisted vectors and chunks from disk. Returns load time in ms."""
        start = time.perf_counter()
        if os.path.exists(self.index_path):
            with open(self.index_path, "r", encoding="utf-8") as f:
                self.store = json.load(f)
        elapsed_ms = (time.perf_counter() - start) * 1000
        return elapsed_ms

    def save(self):
        """Persists the current vector store to disk."""
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(self.store, f, indent=2)

    def clear(self):
        """Clears memory and removes the persisted index file."""
        self.store = []
        if os.path.exists(self.index_path):
            os.remove(self.index_path)

    def add_document(self, text: str, source: str = "manual", chunk_id: int = 0, auto_save: bool = True) -> bool:
        """Embeds a text chunk, stores it with metadata, and persists to disk."""
        vector = get_embedding(text)
        if not vector:
            print(f"[Error] Failed to embed chunk: '{text[:40]}...'")
            return False

        self.store.append({
            "text": text,
            "source": source,
            "chunk_id": chunk_id,
            "vector": vector
        })
        if auto_save:
            self.save()
        return True

    def add_chunks(self, chunks: list[dict]) -> dict:
        """
        Batch-embeds a list of chunk dicts from chunker.py and saves once at the end.
        Returns ingestion telemetry (added count, total seconds, chunks/sec).
        """
        start = time.perf_counter()
        added = 0
        for item in chunks:
            ok = self.add_document(
                text=item["text"],
                source=item.get("source", "file"),
                chunk_id=item.get("chunk_id", 0),
                auto_save=False
            )
            if ok:
                added += 1

        if added > 0:
            self.save()

        elapsed = time.perf_counter() - start
        throughput = added / elapsed if elapsed > 0 else 0.0
        return {
            "added": added,
            "elapsed_s": elapsed,
            "chunks_per_sec": throughput
        }

    def _cosine_similarity(self, v1: list[float], v2: list[float]) -> float:
        dot_product = sum(a * b for a, b in zip(v1, v2))
        mag1 = math.sqrt(sum(a * a for a in v1))
        mag2 = math.sqrt(sum(b * b for b in v2))
        if mag1 == 0 or mag2 == 0:
            return 0.0
        return dot_product / (mag1 * mag2)

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
        """
        Computes Okapi BM25 lexical relevance scores across all stored documents.
        Rewards rare exact terms (e.g. 'KV', 'TTFT', 'M4') over common stopwords.
        """
        query_tokens = _tokenize(query)
        if not query_tokens or not self.store:
            return [0.0] * len(self.store)

        tokenized_docs = [_tokenize(doc["text"]) for doc in self.store]
        num_docs = len(tokenized_docs)
        avg_doc_len = sum(len(d) for d in tokenized_docs) / num_docs

        # Document frequency: how many chunks contain each term
        df = Counter()
        for doc_tokens in tokenized_docs:
            for token in set(doc_tokens):
                df[token] += 1

        scores = []
        for doc_tokens in tokenized_docs:
            doc_len = len(doc_tokens)
            term_counts = Counter(doc_tokens)
            score = 0.0

            for term in query_tokens:
                if term not in term_counts:
                    continue
                freq = term_counts[term]
                n_t = df[term]
                # Standard BM25 IDF + term frequency saturation
                idf = math.log((num_docs - n_t + 0.5) / (n_t + 0.5) + 1.0)
                numerator = freq * (k1 + 1.0)
                denominator = freq + k1 * (1.0 - b + b * (doc_len / avg_doc_len))
                score += idf * (numerator / denominator)

            scores.append(score)

        return scores

    def search(self, query: str, top_k: int = 3, mode: str = "hybrid", rrf_k: int = 60) -> tuple[list[dict], float]:
        """
        Searches stored chunks in 'hybrid' (RRF), 'semantic' (cosine), or 'keyword' (BM25) mode.
        Returns (results_list, search_latency_ms).
        """
        start = time.perf_counter()
        if not self.store:
            return [], 0.0

        # 1. Semantic ranking (Cosine Similarity)
        semantic_scores = [0.0] * len(self.store)
        if mode in ("hybrid", "semantic"):
            query_vec = get_embedding(query)
            if query_vec:
                semantic_scores = [
                    self._cosine_similarity(query_vec, doc["vector"])
                    for doc in self.store
                ]

        # 2. Keyword ranking (BM25)
        bm25_scores = [0.0] * len(self.store)
        if mode in ("hybrid", "keyword"):
            bm25_scores = self._bm25_scores(query)

        # Create sorted index lists (highest score = rank 1)
        semantic_order = sorted(range(len(self.store)), key=lambda i: semantic_scores[i], reverse=True)
        bm25_order = sorted(range(len(self.store)), key=lambda i: bm25_scores[i], reverse=True)

        semantic_ranks = {doc_idx: rank for rank, doc_idx in enumerate(semantic_order, start=1)}
        bm25_ranks = {doc_idx: rank for rank, doc_idx in enumerate(bm25_order, start=1)}

        results = []
        for idx, doc in enumerate(self.store):
            if mode == "semantic":
                final_score = semantic_scores[idx]
            elif mode == "keyword":
                final_score = bm25_scores[idx]
            else:
                # Reciprocal Rank Fusion: 1 / (k + rank)
                rrf_sem = 1.0 / (rrf_k + semantic_ranks[idx])
                rrf_kw = (1.0 / (rrf_k + bm25_ranks[idx])) if bm25_scores[idx] > 0 else 0.0
                final_score = rrf_sem + rrf_kw

            results.append({
                "text": doc["text"],
                "source": doc.get("source", "unknown"),
                "chunk_id": doc.get("chunk_id", 0),
                "score": final_score,
                "cosine": semantic_scores[idx],
                "bm25": bm25_scores[idx]
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        elapsed_ms = (time.perf_counter() - start) * 1000
        return results[:top_k], elapsed_ms


if __name__ == "__main__":
    # Smoke test comparing pure semantic vs. hybrid RRF on exact technical acronyms
    test_index = "test_index.json"
    db = HybridVectorStore(index_path=test_index)
    db.clear()

    sample_docs = [
        {"text": "Dropping old messages from the front invalidated Ollama's KV prefix cache, spiking TTFT by 20x.", "source": "telemetry.md", "chunk_id": 0},
        {"text": "General CPU and RAM memory optimization techniques improve laptop battery efficiency during long tasks.", "source": "hardware.md", "chunk_id": 1},
        {"text": "Apple Silicon M4 Neural Engine accelerates local dense vector embeddings cleanly.", "source": "m4_notes.md", "chunk_id": 2},
    ]

    stats = db.add_chunks(sample_docs)
    print(f"Ingested {stats['added']} chunks in {stats['elapsed_s']:.2f}s ({stats['chunks_per_sec']:.2f} chunks/s)")

    # Verify warm reload speed from disk
    db_reloaded = HybridVectorStore(index_path=test_index)
    reload_ms = db_reloaded.load()
    print(f"Warm disk reload from {test_index}: {reload_ms:.2f} ms\n")

    query = "KV cache TTFT spike"
    results, latency_ms = db_reloaded.search(query, top_k=2, mode="hybrid")
    print(f"Hybrid Search for '{query}' ({latency_ms:.2f} ms):")
    for i, r in enumerate(results, 1):
        print(f"  {i}. RRF={r['score']:.4f} (Cosine={r['cosine']:.4f}, BM25={r['bm25']:.4f}) | [{r['source']}] {r['text']}")

    db_reloaded.clear()