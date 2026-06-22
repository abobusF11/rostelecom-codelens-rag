"""
CodeLens RAG — Embedding model wrapper.

Loads BAAI/bge-m3 via sentence-transformers and provides
batch encoding for chunks and single-query encoding.
Supports MPS (Apple Silicon) acceleration.
"""
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.config import CACHE_DIR, EMBEDDING_DIMENSION, EMBEDDING_MODEL_NAME, INDEX_CACHE
from src.indexer import CodeChunk


def _get_device() -> str:
    """Detect the best available device for PyTorch."""
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


class EmbeddingModel:
    """Wrapper around sentence-transformers for code embedding."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        from sentence_transformers import SentenceTransformer

        self.device = _get_device()
        print(f"[EmbeddingModel] Loading {model_name} on {self.device}...")
        self.model = SentenceTransformer(model_name, device=self.device)
        self.dimension = EMBEDDING_DIMENSION
        print(f"[EmbeddingModel] Model loaded. Dimension: {self.dimension}")

    def encode_texts(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Encode a list of texts into normalized embeddings.

        Returns:
            np.ndarray of shape (len(texts), dimension), float32, L2-normalized.
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,  # L2-normalize for cosine → dot product
        )
        return embeddings.astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string.

        Returns:
            np.ndarray of shape (1, dimension), float32, L2-normalized.
        """
        emb = self.model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return emb.astype(np.float32)


class EmbeddingIndex:
    """Manages chunk embeddings with caching."""

    def __init__(self):
        self.chunks: List[CodeChunk] = []
        self.embeddings: Optional[np.ndarray] = None
        self.chunk_id_to_idx: Dict[str, int] = {}

    def build(
        self,
        chunks: List[CodeChunk],
        model: EmbeddingModel,
    ) -> None:
        """Generate embeddings for all chunks."""
        self.chunks = chunks
        texts = [c.enriched_text for c in chunks]
        print(f"[EmbeddingIndex] Encoding {len(texts)} chunks...")
        self.embeddings = model.encode_texts(texts)
        self.chunk_id_to_idx = {c.chunk_id: i for i, c in enumerate(chunks)}
        print(f"[EmbeddingIndex] Done. Shape: {self.embeddings.shape}")

    def save(self, path: Path = INDEX_CACHE) -> None:
        """Persist index to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "chunks": self.chunks,
            "embeddings": self.embeddings,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"[EmbeddingIndex] Saved to {path}")

    def load(self, path: Path = INDEX_CACHE) -> bool:
        """Load index from disk. Returns True if successful."""
        if not path.exists():
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.chunks = data["chunks"]
        self.embeddings = data["embeddings"]
        self.chunk_id_to_idx = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        print(f"[EmbeddingIndex] Loaded {len(self.chunks)} chunks from cache")
        return True
