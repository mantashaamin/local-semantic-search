#Handles communication with Ollama's local nomic-embed-text model to convert raw text into dense vectors.

import json
# Uses Python's built-in standard library instead of heavy external packages like requests, keeping your requirements.txt feather-light.
import urllib.request

# Points directly to your local Ollama server (http://localhost:11434) using the lightweight nomic-embed-text model.
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
MODEL_NAME = "nomic-embed-text"

def get_embedding(text: str) -> list[float]:
    """
    Sends text to the local Ollama embedding model and returns the vector.
    
    Args:
        text (str): The input text to vectorize.
        
    Returns:
        list[float]: A dense numerical vector representing the text's semantic meaning.
    """
    payload = {
        "model": MODEL_NAME,
        "prompt": text
    }
    
    req = urllib.request.Request(
        OLLAMA_EMBED_URL,
        data=json.dumps(payload).encode("utf-8"), # Serializes your prompt text into JSON format so Ollama's API can parse it.
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    
    try:
        with urllib.request.urlopen(req) as response:
            response_body = response.read().decode("utf-8")
            data = json.loads(response_body)
            return data.get("embedding", [])
    except Exception as e:
        print(f"[Error] Failed to connect to Ollama for embeddings: {e}")
        return []

if __name__ == "__main__": #  A built-in smoke test so you can verify your setup independently.
    # Quick smoke test when running embeddings.py directly
    sample_text = "Applied AI Engineering and local vector databases."
    print(f"Generating embedding for: '{sample_text}'...")
    # Extracts the dense floating-point vector array from Ollama's JSON response.
    vector = get_embedding(sample_text) 
    if vector:
        print(f"Success! Vector dimension size: {len(vector)}")
        print(f"First 5 dimensions: {vector[:5]}")
    else:
        print("Embedding generation failed. Make sure Ollama is running.")