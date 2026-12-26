"""Hybrid retrieval combining BM25, Qdrant dense search, RRF, query rewriting, and reranking."""

from __future__ import annotations

import re
from typing import Any, Literal

from rank_bm25 import BM25Okapi

from sentinelai.config import Settings, get_settings
from sentinelai.rag.embeddings import BaseEmbeddingProvider
from sentinelai.rag.ingestion import date_str_to_int, load_and_chunk_knowledge
from sentinelai.rag.query_rewriter import rewrite_query
from sentinelai.rag.reranker import BaseReranker, NoOpReranker, create_reranker
from sentinelai.rag.vector_store import QdrantVectorStore
from sentinelai.schemas import RetrievedChunk

RetrievalMode = Literal["dense", "bm25", "hybrid"]


def _tokenize_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _payload_to_chunk(
    payload: dict[str, Any],
    dense_score: float = 0.0,
    bm25_score: float = 0.0,
    rrf_score: float = 0.0,
    dense_rank: int | None = None,
    bm25_rank: int | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=str(payload["chunk_id"]),
        doc_id=str(payload["doc_id"]),
        doc_type=payload["doc_type"],
        title=str(payload["title"]),
        service=str(payload["service"]),
        severity=payload["severity"],
        incident_type=str(payload.get("incident_type", "general")),
        doc_date=str(payload.get("doc_date", "2026-10-01")),
        source=str(payload["source"]),
        text=str(payload["text"]),
        bm25_score=round(float(bm25_score), 4),
        dense_score=round(float(dense_score), 4),
        rrf_score=round(float(rrf_score), 6),
        bm25_rank=bm25_rank,
        dense_rank=dense_rank,
    )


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

    return [
        _payload_to_chunk(
            item["payload"],
            dense_score=item["dense_score"],
            bm25_score=item["bm25_score"],
            rrf_score=item["rrf_score"],
            dense_rank=item["dense_rank"],
            bm25_rank=item["bm25_rank"],
        )
        for item in ordered
    ]


class HybridRetriever:
    """Advanced RAG retriever supporting dense, BM25, RRF hybrid, metadata filters, rewriting & reranking."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: BaseEmbeddingProvider | None = None,
        reranker: BaseReranker | None = None,
        force_reindex: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.vector_store = QdrantVectorStore(settings=self.settings, embedder=embedder)
        if reranker is not None:
            self.reranker = reranker
        elif self.settings.enable_reranking:
            self.reranker = create_reranker(
                model_name=self.settings.reranker_model,
                allow_fallback=True,
            )
        else:
            self.reranker = NoOpReranker()

        _, self.chunks = load_and_chunk_knowledge(self.settings)
        self._chunk_payloads: list[dict[str, Any]] = [c.model_dump() for c in self.chunks]
        self._tokenized_corpus: list[list[str]] = [
            _tokenize_bm25(
                f"{c.title} {c.service} {c.incident_type} {c.severity} {c.doc_date} {c.text}"
            )
            for c in self.chunks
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
        incident_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[tuple[dict[str, Any], float]]:
        if self._bm25 is None or not self._chunk_payloads:
            return []
        tokens = _tokenize_bm25(query)
        if not tokens:
            return []

        gte_val = date_str_to_int(date_from)
        lte_val = date_str_to_int(date_to)
        scores = self._bm25.get_scores(tokens)
        scored: list[tuple[dict[str, Any], float]] = []
        for payload, score in zip(self._chunk_payloads, scores):
            if service and payload["service"] != service:
                continue
            if severity and payload["severity"] != severity:
                continue
            if doc_type and payload["doc_type"] != doc_type:
                continue
            if incident_type and payload.get("incident_type") != incident_type:
                continue
            d_int = int(payload.get("doc_date_int") or date_str_to_int(payload.get("doc_date")) or 0)
            if gte_val is not None and d_int < gte_val:
                continue
            if lte_val is not None and d_int > lte_val:
                continue
            scored.append((payload, float(score)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]

    @staticmethod
    def _deduplicate_retrieved(
        chunks: list[RetrievedChunk],
        deduplicate_docs: bool = True,
    ) -> list[RetrievedChunk]:
        seen_docs: set[str] = set()
        seen_texts: set[str] = set()
        unique: list[RetrievedChunk] = []
        for ch in chunks:
            norm_txt = re.sub(r"\s+", " ", ch.text.lower()).strip()
            if norm_txt in seen_texts:
                continue
            if deduplicate_docs and ch.doc_id in seen_docs:
                continue
            seen_docs.add(ch.doc_id)
            seen_texts.add(norm_txt)
            unique.append(ch)
        return unique

    def search(
        self,
        query: str,
        top_k: int = 5,
        service: str | None = None,
        severity: str | None = None,
        doc_type: str | None = None,
        incident_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        strict_filter: bool = False,
        deduplicate_docs: bool = True,
        retrieval_mode: RetrievalMode = "hybrid",
        use_reranking: bool | None = None,
        use_query_rewriting: bool | None = None,
        llm_rewriter=None,
    ) -> list[RetrievedChunk]:
        """Retrieve ranked knowledge chunks with configurable mode, rewriting, filters, and reranking."""
        if not query or not query.strip():
            return []

        do_rewrite = self.settings.enable_query_rewriting if use_query_rewriting is None else use_query_rewriting
        do_rerank = self.settings.enable_reranking if use_reranking is None else use_reranking

        effective_query = query.strip()
        if do_rewrite:
            effective_query, _ = rewrite_query(effective_query, llm_rewriter=llm_rewriter)

        candidate_k = max(15, top_k * 4)
        has_filters = any([service, severity, doc_type, incident_type, date_from, date_to])

        def _run_mode(use_filters: bool) -> list[RetrievedChunk]:
            f_kwargs = {
                "service": service if use_filters else None,
                "severity": severity if use_filters else None,
                "doc_type": doc_type,
                "incident_type": incident_type if use_filters else None,
                "date_from": date_from if use_filters else None,
                "date_to": date_to if use_filters else None,
            }
            if retrieval_mode == "dense":
                d_hits = self.vector_store.search_dense(
                    query=effective_query, limit=candidate_k, **f_kwargs
                )
                return [
                    _payload_to_chunk(p, dense_score=s, rrf_score=s, dense_rank=r)
                    for r, (p, s) in enumerate(d_hits, start=1)
                ]
            if retrieval_mode == "bm25":
                b_hits = self._search_bm25(
                    query=effective_query, limit=candidate_k, **f_kwargs
                )
                return [
                    _payload_to_chunk(p, bm25_score=s, rrf_score=s, bm25_rank=r)
                    for r, (p, s) in enumerate(b_hits, start=1)
                ]
            d_hits = self.vector_store.search_dense(
                query=effective_query, limit=candidate_k, **f_kwargs
            )
            b_hits = self._search_bm25(
                query=effective_query, limit=candidate_k, **f_kwargs
            )
            return reciprocal_rank_fusion(d_hits, b_hits)

        if strict_filter or not has_filters:
            fused = _run_mode(use_filters=has_filters)
        else:
            fused_filtered = _run_mode(use_filters=True)
            fused_global = _run_mode(use_filters=False)
            merged: dict[str, RetrievedChunk] = {}
            for chunk in fused_filtered:
                merged[chunk.chunk_id] = chunk.model_copy(
                    update={"rrf_score": round(chunk.rrf_score * 1.25, 6)}
                )
            for chunk in fused_global:
                if chunk.chunk_id not in merged:
                    merged[chunk.chunk_id] = chunk
            fused = sorted(merged.values(), key=lambda c: c.rrf_score, reverse=True)

        fused = self._deduplicate_retrieved(fused, deduplicate_docs=deduplicate_docs)

        if do_rerank:
            active_reranker = self.reranker if not isinstance(self.reranker, NoOpReranker) else create_reranker(
                model_name=self.settings.reranker_model, allow_fallback=True
            )
            return active_reranker.rerank(query=effective_query, chunks=fused[: max(12, top_k * 3)], top_k=top_k)
        return fused[:top_k]
