#The CLI entry point where you input search queries or item descriptions and view ranked recommendations.

import sys
from store import VectorStore

def print_banner():
    print("=" * 60)
    print("  Local Semantic Search & Recommender (Ollama + nomic-embed-text)")
    print("  100% Offline | Mac M4 Optimized | Zero API Keys")
    print("=" * 60)
    print("Commands:")
    print("  /add <text>   - Add a document to the vector store")
    print("  /search <query> - Search for the most semantically similar documents")
    print("  /list         - View all stored documents")
    print("  exit          - Quit the application")
    print("-" * 60)

def main():
    store = VectorStore()
    
    # Preload some default domain knowledge for demonstration
    default_docs = [
        "Apple Silicon M4 chips feature a powerful 16-core Neural Engine designed for local machine learning acceleration.",
        "Ollama allows developers to run open-source large language models and embedding models locally on consumer hardware.",
        "Semantic search uses high-dimensional vector embeddings and cosine similarity to retrieve text by meaning rather than keywords.",
        "Python virtual environments isolate project dependencies to keep local development clean and organized."
    ]
    
    print("[Info] Preloading default knowledge base...")
    for doc in default_docs:
        store.add_document(doc)
    
    print_banner()

    while True:
        try:
            user_input = input("\n> ").strip()
            if not user_input:
                continue

            if user_input.lower() == "exit":
                print("Exiting Semantic Search Engine. Goodbye!")
                break

            elif user_input.startswith("/add "):
                doc_text = user_input[5:].strip()
                if doc_text:
                    store.add_document(doc_text)
                else:
                    print("[Error] Please provide text to add. Usage: /add <text>")

            elif user_input.startswith("/search "):
                query = user_input[8:].strip()
                if query:
                    print(f"\nSearching for: '{query}' (Top 3 results):")
                    results = store.search(query, top_k=3)
                    if results:
                        for i, (text, score) in enumerate(results, 1):
                            print(f"\n  {i}. [Score: {score:.4f}]")
                            print(f"     {text}")
                    else:
                        print("[Info] No matching documents found.")
                else:
                    print("[Error] Please provide a query. Usage: /search <query>")

            elif user_input.lower() == "/list":
                print(f"\nStored Documents ({len(store.store)} total):")
                for i, doc in enumerate(store.store, 1):
                    print(f"  {i}. {doc['text']}")

            else:
                print("[Error] Unknown command. Use /add, /search, /list, or exit.")

        except KeyboardInterrupt:
            print("\nExiting...")
            sys.exit(0)

if __name__ == "__main__":
    main()