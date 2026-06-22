"""
CodeLens RAG — Optional LLM integration via Ollama.

Provides a thin wrapper around the Ollama REST API for generating
natural-language answers grounded in retrieved code chunks.
Gracefully degrades if Ollama is not running.
"""
import json
from typing import List, Optional

import requests

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT
from src.indexer import CodeChunk


def is_ollama_available() -> bool:
    """Check whether the Ollama server is reachable."""
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def generate_answer(
    query: str,
    chunks: List[CodeChunk],
    model: str = OLLAMA_MODEL,
) -> Optional[str]:
    """Generate a natural-language answer using retrieved code chunks.

    Args:
        query: The user's original question.
        chunks: Top-K code chunks from the retrieval pipeline.
        model: Ollama model name to use.

    Returns:
        The generated answer text, or None if Ollama is unavailable.
    """
    if not is_ollama_available():
        return None

    # Build context from retrieved chunks
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"### Fragment {i}: `{chunk.chunk_id}`\n"
            f"Type: {chunk.chunk_type} | File: {chunk.file_path}\n"
            f"```python\n{chunk.source_code}\n```"
        )
    context = "\n\n".join(context_parts)

    prompt = f"""You are a code analysis assistant. Based on the following code fragments 
from the gymhero project (a FastAPI application for managing workout plans), 
answer the user's question in detail. Reference specific functions, classes, 
and line numbers when relevant. Respond in the same language as the question.

## Retrieved Code Fragments

{context}

## User Question

{query}

## Answer
"""

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "num_predict": 1024,
                },
            },
            timeout=OLLAMA_TIMEOUT,
        )
        if response.status_code == 200:
            data = response.json()
            return data.get("response", "")
    except Exception:
        pass

    return None
