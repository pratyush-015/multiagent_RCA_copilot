"""Node C: Knowledge Agent — hybrid BM25 + Qdrant + RRF retrieval of runbooks & incidents."""

from __future__ import annotations

import time
from typing import Any

from sentinelai.config import Settings, get_settings
from sentinelai.rag.hybrid_search import HybridRetriever
from sentinelai.schemas import InvestigationState

_RETRIEVER_CACHE: dict[str, HybridRetriever] = {}

OTEL_SERVICE_TO_KB_SERVICE: dict[str, str] = {
    "checkout": "checkout-service",
    "payment": "payment-service",
    "cart": "cart-service",
    "product-catalog": "catalog-service",
    "recommendation": "recommendation-service",
    "ad": "recommendation-service",
    "shipping": "fulfillment-service",
    "astronomy-db": "order-service",
    "frontend": "api-gateway",
}


def get_shared_retriever(settings: Settings | None = None) -> HybridRetriever:
    """Return a cached HybridRetriever per Qdrant path to avoid redundant indexing."""
    cfg = settings or get_settings()
    key = f"{cfg.qdrant_path.resolve()}::{cfg.qdrant_collection}::{cfg.embedding_model}"
    if key not in _RETRIEVER_CACHE:
        _RETRIEVER_CACHE[key] = HybridRetriever(settings=cfg)
    return _RETRIEVER_CACHE[key]


def run_knowledge_node(
    state: InvestigationState,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """LangGraph Node C: Retrieve relevant runbooks and historical incidents via hybrid RRF."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    triage = state["triage"]
    investigation = state["investigation"]

    service = triage["affected_service"]
    kb_service = OTEL_SERVICE_TO_KB_SERVICE.get(service, service)
    severity = triage["classified_severity"]
    description = state.get("incident_description", "")
    error_patterns = investigation.get("error_patterns", [])

    # Build a rich retrieval query combining incident description, service, and top log errors
    query_parts = [description, f"service: {service}", f"severity: {severity}"]
    if error_patterns:
        query_parts.extend(error_patterns[:4])
    query = " | ".join(part for part in query_parts if part)

    retriever = get_shared_retriever(cfg)
    retrieved = retriever.search(
        query=query,
        top_k=5,
        service=kb_service,
        severity=severity,
        strict_filter=False,
        deduplicate_docs=True,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    trace = list(state.get("node_trace", []))
    trace.append(
        {
            "node": "knowledge_agent",
            "status": "completed" if retrieved else "warning",
            "duration_ms": elapsed_ms,
            "summary": (
                f"Retrieved {len(retrieved)} hybrid RRF documents "
                f"({', '.join(c.doc_id for c in retrieved[:3])})."
            ),
        }
    )

    return {
        "retrieved_docs": [c.model_dump() for c in retrieved],
        "retrieval_metadata": {
            "query": query,
            "service_filter": service,
            "severity_filter": severity,
            "fusion_method": "Reciprocal Rank Fusion (k=60)",
            "embedding_provider": retriever.vector_store.embedder.name,
            "num_results": len(retrieved),
        },
        "node_trace": trace,
    }
