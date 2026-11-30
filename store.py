# Manages document chunks, stores vector embeddings in memory, and computes cosine similarity for fast vector retrieval.

import math
from embeddings import get_embedding

class VectorStore:
    """
    A lightweight, in-memory vector store that stores text chunks 
    and performs cosine similarity search.
    """
    def __init__(self):
        self.store = []  # : A clean list acting as our in-memory database holding dictionaries of raw text and its 768-dimensional vector.

    def add_document(self, text: str):
        """
        Embeds a document text and adds it to the store.
        """
        vector = get_embedding(text)
        if vector:
            self.store.append({"text": text, "vector": vector})
            print(f"[Store] Added document: '{text[:40]}...'")
        else:
            print(f"[Error] Failed to embed document: '{text[:40]}...'")

# Computes the angle between two vectors mathematically using standard Python (math.sqrt and zip). A score of 1.0 means identical meaning, while 0.0 means unrelated.
    def _cosine_similarity(self, v1: list[float], v2: list[float]) -> float:
        """
        Computes the cosine similarity between two vectors.
        Formula: (A · B) / (||A|| × ||B||)
        """
        dot_product = sum(a * b for a, b in zip(v1, v2))
        magnitude_v1 = math.sqrt(sum(a ** 2 for a in v1))
        magnitude_v2 = math.sqrt(sum(b ** 2 for b in v2))
        
        if magnitude_v1 == 0 or magnitude_v2 == 0:
            return 0.0
        
        return dot_product / (magnitude_v1 * magnitude_v2)

#Converts your search query into a vector on the fly, computes similarity against every stored document, sorts them from highest score to lowest, and returns the top results.
    def search(self, query: str, top_k: int = 2) -> list[tuple[str, float]]:
        """
        Searches the store for the top_k most semantically similar documents.
        
        Returns:
            list[tuple[str, float]]: A list of (document_text, similarity_score) tuples.
        """
        query_vector = get_embedding(query)
        if not query_vector:
            print("[Error] Failed to embed search query.")
            return []

        scored_docs = []
        for doc in self.store:
            score = self._cosine_similarity(query_vector, doc["vector"])
            scored_docs.append((doc["text"], score))

        # Sort by similarity score descending (highest score = most relevant)
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return scored_docs[:top_k]

if __name__ == "__main__":
    # Smoke test for VectorStore
    db = VectorStore()
    db.add_document("Apple Silicon M4 chips deliver incredible power efficiency and fast neural engine performance.")
    db.add_document("Python is a popular programming language widely used in machine learning and AI engineering.")
    db.add_document("The quick brown fox jumps over the lazy dog.")

    query = "How are M4 Mac processors for AI workloads?"
    print(f"\nSearching for: '{query}'\n")
    results = db.search(query, top_k=2)

    for i, (text, score) in enumerate(results, 1):
        print(f"{i}. Score: {score:.4f} | Text: {text}")