#The CLI entry point where you input search queries or item descriptions and view ranked recommendations.

import os
import sys
from chunker import load_and_chunk_file
from store import HybridVectorStore


def print_banner(doc_count: int, load_ms: float):
    print("=" * 68)
    print("  Local Hybrid Search Engine v2 (Ollama + BM25 + Cosine RRF)")
    print(f"  Loaded {doc_count} chunks from index.json in {load_ms:.2f} ms")
    print("=" * 68)
    print("Commands:")
    print("  /ingest <filepath>  - Chunk, embed, and persist a .txt or .md file")
    print("  /add <text>         - Add a single manual note to the index")
    print("  /search <query>     - Hybrid search (Cosine + BM25 via RRF)")
    print("  /semantic <query>   - Pure vector search (Cosine Similarity only)")
    print("  /keyword <query>    - Pure lexical search (Okapi BM25 only)")
    print("  /stats              - Show index size, sources, and disk usage")
    print("  /clear              - Wipe memory and delete index.json")
    print("  exit                - Quit")
    print("-" * 68)


def display_results(results: list[dict], latency_ms: float, mode: str):
    if not results:
        print("[Info] Index is empty. Use /ingest <filepath> or /add <text> first.")
        return

    print(f"\n[{mode.upper()} SEARCH | {latency_ms:.2f} ms | Top {len(results)} matches]")
    for i, r in enumerate(results, 1):
        print(
            f"\n  {i}. Score={r['score']:.4f} "
            f"(Cosine={r['cosine']:.4f} | BM25={r['bm25']:.4f}) "
            f"[{r['source']} #{r['chunk_id']}]"
        )
        print(f"     {r['text']}")


def main():
    store = HybridVectorStore()
    load_ms = store.load()

    # Seed with default knowledge only if index.json does not exist yet
    if not store.store:
        print("[Info] No existing index.json found. Seeding default knowledge base...")
        seed_notes = [
            ("Apple Silicon M4 chips feature a 16-core Neural Engine designed for local machine learning acceleration.", "m4_hardware.md", 0),
            ("Dropping old messages from the front invalidated Ollama's KV prefix cache, spiking TTFT by 20x.", "llm_telemetry.md", 0),
            ("Hybrid retrieval merges dense vector cosine similarity with sparse BM25 keyword scores using Reciprocal Rank Fusion.", "architecture.md", 0),
        ]
        for text, src, cid in seed_notes:
            store.add_document(text, source=src, chunk_id=cid, auto_save=False)
        store.save()
        load_ms = store.load()

    print_banner(len(store.store), load_ms)

    while True:
        try:
            user_input = input("\n> ").strip()
            if not user_input:
                continue

            if user_input.lower() == "exit":
                print("Exiting Hybrid Search Engine. Goodbye!")
                break

            elif user_input.startswith("/ingest "):
                filepath = user_input[8:].strip()
                try:
                    chunks = load_and_chunk_file(filepath, chunk_size=350, overlap=75)
                    print(f"[Ingest] Sliced '{filepath}' into {len(chunks)} chunks. Embedding...")
                    stats = store.add_chunks(chunks)
                    print(
                        f"[Done] Added {stats['added']} chunks in {stats['elapsed_s']:.2f}s "
                        f"({stats['chunks_per_sec']:.2f} chunks/s) -> saved to {store.index_path}"
                    )
                except Exception as e:
                    print(f"[Error] Ingestion failed: {e}")

            elif user_input.startswith("/add "):
                text = user_input[5:].strip()
                if text:
                    ok = store.add_document(text, source="manual", chunk_id=len(store.store))
                    if ok:
                        print(f"[Saved] Added and persisted chunk #{len(store.store) - 1}.")
                else:
                    print("[Error] Usage: /add <text>")

            elif user_input.startswith("/search "):
                query = user_input[8:].strip()
                if query:
                    results, ms = store.search(query, top_k=3, mode="hybrid")
                    display_results(results, ms, mode="hybrid")
                else:
                    print("[Error] Usage: /search <query>")

            elif user_input.startswith("/semantic "):
                query = user_input[10:].strip()
                if query:
                    results, ms = store.search(query, top_k=3, mode="semantic")
                    display_results(results, ms, mode="semantic")
                else:
                    print("[Error] Usage: /semantic <query>")

            elif user_input.startswith("/keyword "):
                query = user_input[9:].strip()
                if query:
                    results, ms = store.search(query, top_k=3, mode="keyword")
                    display_results(results, ms, mode="keyword")
                else:
                    print("[Error] Usage: /keyword <query>")

            elif user_input.lower() == "/stats":
                sources = set(d.get("source", "unknown") for d in store.store)
                disk_kb = (os.path.getsize(store.index_path) / 1024) if os.path.exists(store.index_path) else 0.0
                print(f"\n[Index Stats]")
                print(f"  Total Chunks : {len(store.store)}")
                print(f"  Sources      : {', '.join(sorted(sources)) if sources else 'None'}")
                print(f"  Disk Size    : {disk_kb:.2f} KB ({store.index_path})")

            elif user_input.lower() == "/clear":
                store.clear()
                print("[Cleared] Memory wiped and index.json deleted.")

            else:
                print("[Error] Unknown command. Try /ingest, /add, /search, /semantic, /keyword, /stats, /clear, or exit.")

        except KeyboardInterrupt:
            print("\nExiting...")
            sys.exit(0)


if __name__ == "__main__":
    main()