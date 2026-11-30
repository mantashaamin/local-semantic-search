# Local Semantic Search & Recommender

An offline, zero-API-key semantic search and recommendation engine built in Python, optimized for Apple Silicon Mac M4. It converts text into high-dimensional vectors locally using Ollama and performs in-memory similarity matching via cosine similarity.

---

## Why I Built This
Traditional keyword search (`Ctrl+F` or SQL `LIKE`) fails when exact words don't overlap. This project builds a local semantic retrieval pipeline from scratch to search and rank documents based on **underlying meaning**, entirely on-device without relying on external cloud APIs.

---

## Key Features
- **Offline & Local:** Powered by Ollama (`nomic-embed-text`) running locally on Apple Silicon without external API keys.
- **Deep Semantic Matching:** Converts text into 768-dimensional dense vectors and ranks results using mathematical cosine similarity.
- **In-Memory Vector Store:** Fast search across custom document knowledge bases without external vector database dependencies.
- **Interactive CLI:** Built-in commands to add new documents, run semantic queries, and list stored content.

---

## Architecture & Project Structure

```text
local-semantic-search/
├── embeddings.py      # Communicates with Ollama for local text vectorization
├── store.py           # In-memory vector store & cosine similarity math
├── main.py            # Interactive CLI entry point
├── requirements.txt   # Project dependencies (zero third-party packages required)
└── DESIGN_DOC.md      # Detailed engineering specs & mathematical formulas
```

---

## Mac M4 Setup & Quickstart

1. **Prerequisites:** Ensure [Ollama](https://ollama.com) is installed and running on your Mac.
2. **Pull the Embedding Model:**
   ```bash
   ollama pull nomic-embed-text
   ```
3. **Clone & Set Up Virtual Environment:**
   ```bash
   git clone [https://github.com/mantashaamin/local-semantic-search.git](https://github.com/mantashaamin/local-semantic-search.git)
   cd local-semantic-search
   python3 -m venv venv
   source venv/bin/activate
   ```
4. **Run the Search CLI:**
   ```bash
   python3 main.py
   ```

---

## CLI Commands

- `/search <query>` — Finds the top semantically relevant documents.
- `/add <text>` — Embeds and adds a new document to the vector store.
- `/list` — Displays all currently stored knowledge chunks.
- `exit` — Quits the application.

---

## Example Benchmark Output

```text
> /search How do Macs handle local AI?

Searching for: 'How do Macs handle local AI?' (Top 3 results):

1. [Score: 0.6570]
     Apple Silicon M4 chips feature a powerful 16-core Neural Engine designed for local machine learning acceleration.

2. [Score: 0.5089]
     Ollama allows developers to run open-source large language models and embedding models locally on consumer hardware.
```