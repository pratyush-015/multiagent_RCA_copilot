"""Embedding providers for SentinelAI RAG with SentenceTransformers and local fallback."""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod

import numpy as np


class BaseEmbeddingProvider(ABC):
    """Extensible interface for text embedding providers (P0 local / P1 cloud)."""

    name: str
    dimension: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents into fixed-dimension dense vectors."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""


class DeterministicHashEmbeddings(BaseEmbeddingProvider):
    """Lightweight deterministic 384-d embeddings using signed n-gram hashing.

    Provides zero-dependency, offline-safe dense vectors with cosine similarity
    semantics when HuggingFace weights are unavailable locally.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.name = "deterministic-hash-384"
        self.dimension = dimension

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        words = re.findall(r"[a-z0-9_]+", text.lower())
        tokens = list(words)
        # Add word bigrams and 4-char subwords for robustness to naming variations
        for i in range(len(words) - 1):
            tokens.append(f"{words[i]}_{words[i + 1]}")
        for w in words:
            if len(w) >= 4:
                for i in range(len(w) - 3):
                    tokens.append(f"#{w[i:i+4]}")
        return tokens

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = self._tokenize(text)
        if not tokens:
            vec[0] = 1.0
            return vec.tolist()

        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dimension
            sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
            weight = 1.0 + math.log1p(1.0)
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class SentenceTransformerEmbeddings(BaseEmbeddingProvider):
    """SentenceTransformers embedding provider (defaults to all-MiniLM-L6-v2)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        import os

        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self._model = SentenceTransformer(model_name, local_files_only=True)
        self.dimension = int(self._model.get_sentence_embedding_dimension() or 384)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]

    def embed_query(self, text: str) -> list[float]:
        vec = self._model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
        return vec.tolist()


_PROVIDER_CACHE: dict[str, BaseEmbeddingProvider] = {}


def create_embedding_provider(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    allow_fallback: bool = True,
) -> BaseEmbeddingProvider:
    """Create or return a cached embedding provider, falling back cleanly if offline."""
    cache_key = f"{model_name}::fallback={allow_fallback}"
    if cache_key in _PROVIDER_CACHE:
        return _PROVIDER_CACHE[cache_key]

    if model_name in ("deterministic-hash", "hash", "local-fallback"):
        provider: BaseEmbeddingProvider = DeterministicHashEmbeddings(dimension=384)
        _PROVIDER_CACHE[cache_key] = provider
        return provider

    try:
        provider = SentenceTransformerEmbeddings(model_name=model_name)
    except Exception:
        if not allow_fallback:
            raise
        provider = DeterministicHashEmbeddings(dimension=384)

    _PROVIDER_CACHE[cache_key] = provider
    return provider
