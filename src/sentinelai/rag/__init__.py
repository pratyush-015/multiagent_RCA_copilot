"""Hybrid RAG package: ingestion, embeddings, Qdrant vector store, and RRF search."""

from sentinelai.rag.embeddings import (
    BaseEmbeddingProvider,
    DeterministicHashEmbeddings,
    SentenceTransformerEmbeddings,
    create_embedding_provider,
)
from sentinelai.rag.hybrid_search import (
    BaseReranker,
    HybridRetriever,
    NoOpReranker,
    reciprocal_rank_fusion,
)
from sentinelai.rag.ingestion import DocumentChunk, chunk_knowledge_documents, load_and_chunk_knowledge
from sentinelai.rag.vector_store import QdrantVectorStore, close_local_qdrant_clients

__all__ = [
    "BaseEmbeddingProvider",
    "BaseReranker",
    "DeterministicHashEmbeddings",
    "DocumentChunk",
    "HybridRetriever",
    "NoOpReranker",
    "QdrantVectorStore",
    "SentenceTransformerEmbeddings",
    "chunk_knowledge_documents",
    "close_local_qdrant_clients",
    "create_embedding_provider",
    "load_and_chunk_knowledge",
    "reciprocal_rank_fusion",
]
