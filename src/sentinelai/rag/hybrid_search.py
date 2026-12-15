"""Hybrid retrieval combining BM25, Qdrant dense search, and Reciprocal Rank Fusion."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any

from rank_bm25 import BM25Okapi

from sentinelai.config import Settings, get_settings
from sentinelai.rag.embeddings import BaseEmbeddingProvider
from sentinelai.rag.ingestion import DocumentChunk, load_and_chunk_knowledge
from sentinelai.rag.vector_store import QdrantVectorStore
from sentinelai.schemas import RetrievedChunk


class BaseReranker(ABC):
    """P1-ready reranker interface (e.g., cross-encoder reranker)."""

    @abstractmethod
    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """Rerank retrieved chunks for the given query."""


class NoOpReranker(BaseReranker):
    """Default P0 reranker preserving Reciprocal Rank Fusion ordering."""

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        return chunks[:top_k]


def _tokenize_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def reciprocal_rank_fusion(
    dense_results: list[tuple[dict[str, Any], float]],
    bm25_results: list[tuple[dict[str, Any], float]],
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Combine dense and BM25 rankings using Reciprocal Rank Fusion (RRF)."""
    fused: dict[str, dict[str, Any]] = {}

    for rank, (payload, score) in enumerate(dense_results, start=1):
        cid = str(payload["chunk_id"])
        entry = fused.setdefault(
            cid,
            {
                "payload": payload,
                "dense_score": 0.0,
                "bm25_score": 0.0,
                "dense_rank": None,
                "bm25_rank": None,
                "rrf_score": 0.0,
            },
        )
        entry["dense_score"] = score
        entry["dense_rank"] = rank
        entry["rrf_score"] += 1.0 / (rrf_k + rank)

    for rank, (payload, score) in enumerate(bm25_results, start=1):
        cid = str(payload["chunk_id"])
        entry = fused.setdefault(
            cid,
            {
                "payload": payload,
                "dense_score": 0.0,
                "bm25_score": 0.0,
                "dense_rank": None,
                "bm25_rank": None,
                "rrf_score": 0.0,
            },
        )
        entry["bm25_score"] = score
        entry["bm25_rank"] = rank
        entry["rrf_score"] += 1.0 / (rrf_k + rank)

    ordered = sorted(
        fused.values(),
        key=lambda item: (item["rrf_score"], item["dense_score"], item["bm25_score"]),
        reverse=True,
    )

    chunks: list[RetrievedChunk] = []
    for item in ordered:
        p = item["payload"]
        chunks.append(
            RetrievedChunk(
                chunk_id=p["chunk_id"],
                doc_id=p["doc_id"],
                doc_type=p["doc_type"],
                title=p["title"],
                service=p["service"],
                severity=p["severity"],
                source=p["source"],
                text=p["text"],
                bm25_score=round(float(item["bm25_score"]), 4),
                dense_score=round(float(item["dense_score"]), 4),
                rrf_score=round(float(item["rrf_score"]), 6),
                bm25_rank=item["bm25_rank"],
                dense_rank=item["dense_rank"],
            )
        )
    return chunks


class HybridRetriever:
    """Hybrid BM25 + Qdrant Dense Vector + RRF retriever with metadata filtering."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: BaseEmbeddingProvider | None = None,
        reranker: BaseReranker | None = None,
        force_reindex: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.vector_store = QdrantVectorStore(settings=self.settings, embedder=embedder)
        self.reranker = reranker or NoOpReranker()

        _, self.chunks = load_and_chunk_knowledge(self.settings)
        self._chunk_payloads: list[dict[str, Any]] = [c.model_dump() for c in self.chunks]
        self._tokenized_corpus: list[list[str]] = [
            _tokenize_bm25(f"{c.title} {c.service} {c.severity} {c.text}") for c in self.chunks
        ]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None

        if force_reindex or not self.vector_store.collection_exists_and_populated():
            self.vector_store.recreate_and_index(self.chunks)

    def _search_bm25(
        self,
        query: str,
        limit: int = 10,
        service: str | None = None,
        severity: str | None = None,
        doc_type: str | None = None,
    ) -> list[tuple[dict[str, Any], float]]:
        if self._bm25 is None or not self._chunk_payloads:
            return []
        tokens = _tokenize_bm25(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        scored: list[tuple[dict[str, Any], float]] = []
        for payload, score in zip(self._chunk_payloads, scores):
            if service and payload["service"] != service:
                continue
            if severity and payload["severity"] != severity:
                continue
            if doc_type and payload["doc_type"] != doc_type:
                continue
            scored.append((payload, float(score)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]

    def search(
        self,
        query: str,
        top_k: int = 5,
        service: str | None = None,
        severity: str | None = None,
        doc_type: str | None = None,
        strict_filter: bool = False,
        deduplicate_docs: bool = True,
    ) -> list[RetrievedChunk]:
        """Retrieve ranked knowledge chunks via BM25 + Qdrant + RRF.

        When ``strict_filter`` is False and filters are provided, both filtered and
        unfiltered matches are fused so service-specific docs rank highly while
        relevant cross-service runbooks remain discoverable.
        """
        if not query or not query.strip():
            return []

        candidate_k = max(12, top_k * 3)

        dense_filtered = self.vector_store.search_dense(
            query=query,
            limit=candidate_k,
            service=service,
            severity=severity,
            doc_type=doc_type,
        )
        bm25_filtered = self._search_bm25(
            query=query,
            limit=candidate_k,
            service=service,
            severity=severity,
            doc_type=doc_type,
        )

        if strict_filter or (service is None and severity is None and doc_type is None):
            fused = reciprocal_rank_fusion(dense_filtered, bm25_filtered)
        else:
            # Combine metadata-filtered boost with global search so cross-service
            # dependencies (e.g. checkout-service -> payment-service) are still found.
            dense_global = self.vector_store.search_dense(
                query=query, limit=candidate_k, doc_type=doc_type
            )
            bm25_global = self._search_bm25(
                query=query, limit=candidate_k, doc_type=doc_type
            )
            fused_filtered = reciprocal_rank_fusion(dense_filtered, bm25_filtered)
            fused_global = reciprocal_rank_fusion(dense_global, bm25_global)

            merged: dict[str, RetrievedChunk] = {}
            for chunk in fused_filtered:
                boosted = chunk.model_copy(
                    update={"rrf_score": round(chunk.rrf_score * 1.25, 6)}
                )
                merged[chunk.chunk_id] = boosted
            for chunk in fused_global:
                if chunk.chunk_id not in merged:
                    merged[chunk.chunk_id] = chunk
            fused = sorted(merged.values(), key=lambda c: c.rrf_score, reverse=True)

        if deduplicate_docs:
            seen_docs: set[str] = set()
            unique_chunks: list[RetrievedChunk] = []
            for ch in fused:
                if ch.doc_id not in seen_docs:
                    seen_docs.add(ch.doc_id)
                    unique_chunks.append(ch)
            fused = unique_chunks

        return self.reranker.rerank(query=query, chunks=fused, top_k=top_k)
