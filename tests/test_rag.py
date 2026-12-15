"""Unit tests for Qdrant persistence, BM25, RRF fusion, and metadata filtering."""

from __future__ import annotations

from pathlib import Path

from sentinelai.config import Settings
from sentinelai.data.generators import generate_all_datasets
from sentinelai.rag.embeddings import DeterministicHashEmbeddings, create_embedding_provider
from sentinelai.rag.hybrid_search import HybridRetriever, reciprocal_rank_fusion
from sentinelai.rag.vector_store import close_local_qdrant_clients


def _make_settings(tmp_path: Path) -> Settings:
    cfg = Settings(
        qdrant_path=tmp_path / "qdrant",
        data_dir=tmp_path / "data",
        demo_data_dir=tmp_path / "data" / "demo",
        knowledge_dir=tmp_path / "data" / "knowledge",
        artifacts_dir=tmp_path / "artifacts",
        approvals_file=tmp_path / "data" / "approvals.json",
        embedding_model="deterministic-hash",
    )
    cfg.ensure_directories()
    return cfg


def test_deterministic_fallback_embedding() -> None:
    provider = create_embedding_provider(model_name="nonexistent/model-xyz", allow_fallback=True)
    assert isinstance(provider, DeterministicHashEmbeddings)
    vec = provider.embed_query("checkout database connection pool timeout")
    assert len(vec) == 384


def test_reciprocal_rank_fusion_combines_rankings() -> None:
    p1 = {
        "chunk_id": "A#1",
        "doc_id": "RUNBOOK-DB-001",
        "doc_type": "runbook",
        "title": "DB Pool",
        "service": "checkout-service",
        "severity": "CRITICAL",
        "source": "knowledge/runbooks/RUNBOOK-DB-001.md",
        "text": "Pool exhausted",
    }
    p2 = {
        "chunk_id": "B#1",
        "doc_id": "INCIDENT-004",
        "doc_type": "historical_incident",
        "title": "Checkout Outage",
        "service": "checkout-service",
        "severity": "CRITICAL",
        "source": "knowledge/incidents/INCIDENT-004.md",
        "text": "Checkout HikariCP",
    }
    fused = reciprocal_rank_fusion([(p1, 0.9), (p2, 0.7)], [(p2, 5.2), (p1, 2.1)])
    assert len(fused) == 2
    assert all(c.rrf_score > 0 for c in fused)
    assert {c.doc_id for c in fused} == {"RUNBOOK-DB-001", "INCIDENT-004"}


def test_hybrid_retriever_qdrant_and_metadata_filter(tmp_path: Path) -> None:
    try:
        cfg = _make_settings(tmp_path)
        generate_all_datasets(cfg)
        retriever = HybridRetriever(settings=cfg, force_reindex=True)

        results = retriever.search(
            query="HikariPool connection pool exhausted checkout latency",
            top_k=5,
            service="checkout-service",
            strict_filter=False,
        )
        doc_ids = [r.doc_id for r in results]
        assert "RUNBOOK-DB-001" in doc_ids
        assert "INCIDENT-004" in doc_ids
        assert all(len(r.text) > 20 for r in results)

        strict_results = retriever.search(
            query="Redis cache miss storm",
            top_k=5,
            service="catalog-service",
            doc_type="runbook",
            strict_filter=True,
        )
        assert strict_results
        assert all(r.service == "catalog-service" and r.doc_type == "runbook" for r in strict_results)
    finally:
        close_local_qdrant_clients()
