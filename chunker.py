import os

def chunk_text(text: str, chunk_size: int = 350, overlap: int = 75) -> list[str]:
    """
    Splits a long string into overlapping character windows, snapping to word
    boundaries so words aren't sliced in half.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    # Normalize whitespace so newlines/tabs don't waste character budget
    cleaned_text = " ".join(text.split())
    if not cleaned_text:
        return []

    chunks = []
    start = 0
    text_length = len(cleaned_text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        # Snap 'end' backward to the nearest space so we don't chop a word in half
        if end < text_length:
            last_space = cleaned_text.rfind(" ", start, end)
            if last_space > start:
                end = last_space

        chunk = cleaned_text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end == text_length:
            break

        # Step forward by (chunk_size - overlap), snapping to a clean word start
        next_start = max(start + 1, end - overlap)
        first_space = cleaned_text.find(" ", next_start, end)
        if first_space != -1:
            next_start = first_space + 1

        start = next_start

    return chunks


def load_and_chunk_file(filepath: str, chunk_size: int = 350, overlap: int = 75) -> list[dict]:
    """
    Reads a .txt or .md file and returns a list of structured chunk dictionaries
    with source metadata.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    with open(filepath, "r", encoding="utf-8") as f:
        raw_text = f.read()

    raw_chunks = chunk_text(raw_text, chunk_size=chunk_size, overlap=overlap)
    filename = os.path.basename(filepath)

    return [
        {
            "text": chunk,
            "source": filename,
            "chunk_id": idx
        }
        for idx, chunk in enumerate(raw_chunks)
    ]


if __name__ == "__main__":
    # Smoke test: chunk your own DESIGN_DOC.md file!
    test_file = "DESIGN_DOC.md"
    if os.path.exists(test_file):
        chunks = load_and_chunk_file(test_file, chunk_size=250, overlap=50)
        print(f"Successfully sliced '{test_file}' into {len(chunks)} overlapping chunks:\n")
        for c in chunks[:3]:
            print(f"--- [Chunk {c['chunk_id']} | Source: {c['source']}] ---")
            print(c["text"])
            print()
    else:
        print("DESIGN_DOC.md not found for smoke test.")