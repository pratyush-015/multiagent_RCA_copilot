"""Hybrid RAG package: ingestion, embeddings, Qdrant vector store, rewriting, reranking, and RRF."""

from sentinelai.rag.embeddings import (
    BaseEmbeddingProvider,
    DeterministicHashEmbeddings,
    SentenceTransformerEmbeddings,
    create_embedding_provider,
)
from sentinelai.rag.hybrid_search import HybridRetriever, reciprocal_rank_fusion
from sentinelai.rag.ingestion import (
    DocumentChunk,
    chunk_knowledge_documents,
    date_str_to_int,
    deduplicate_chunks,
    load_and_chunk_knowledge,
)
from sentinelai.rag.query_rewriter import rewrite_query, rewrite_query_deterministic
from sentinelai.rag.reranker import (
    BaseReranker,
    CrossEncoderReranker,
    LexicalCrossScoreReranker,
    NoOpReranker,
    create_reranker,
)
from sentinelai.rag.vector_store import QdrantVectorStore, close_local_qdrant_clients

__all__ = [
    "BaseEmbeddingProvider",
    "BaseReranker",
    "CrossEncoderReranker",
    "DeterministicHashEmbeddings",
    "DocumentChunk",
    "HybridRetriever",
    "LexicalCrossScoreReranker",
    "NoOpReranker",
    "QdrantVectorStore",
    "SentenceTransformerEmbeddings",
    "chunk_knowledge_documents",
    "close_local_qdrant_clients",
    "create_embedding_provider",
    "create_reranker",
    "date_str_to_int",
    "deduplicate_chunks",
    "load_and_chunk_knowledge",
    "reciprocal_rank_fusion",
    "rewrite_query",
    "rewrite_query_deterministic",
]
