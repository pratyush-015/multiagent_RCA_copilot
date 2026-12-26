"""Node C: Knowledge Agent — advanced hybrid RAG with rewriting, reranking & injection defense."""

from __future__ import annotations

import time
from typing import Any

from sentinelai.agents.llm_adapter import KnowledgeAssessmentLLMOutput, SentinelLLMClient
from sentinelai.config import Settings, get_settings
from sentinelai.rag.hybrid_search import HybridRetriever
from sentinelai.rag.query_rewriter import rewrite_query
from sentinelai.schemas import InvestigationState
from sentinelai.security.prompt_guard import scan_text_for_injection, wrap_untrusted_evidence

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
    key = (
        f"{cfg.qdrant_path.resolve()}::{cfg.qdrant_collection}::"
        f"{cfg.embedding_model}::{cfg.reranker_model}"
    )
    if key not in _RETRIEVER_CACHE:
        _RETRIEVER_CACHE[key] = HybridRetriever(settings=cfg)
    return _RETRIEVER_CACHE[key]


def run_knowledge_node(
    state: InvestigationState,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """LangGraph Node C: Retrieve, rerank, scan for prompt injections, and assess evidence."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    triage = state["triage"]
    investigation = state["investigation"]
    attempts = int(state.get("retrieval_attempts", 0)) + 1

    service = triage["affected_service"]
    kb_service = OTEL_SERVICE_TO_KB_SERVICE.get(service, service)
    severity = triage["classified_severity"]
    incident_type = state.get("incident_type_filter")
    date_from = state.get("date_from_filter")
    date_to = state.get("date_to_filter")
    description = state.get("incident_description", "")
    error_patterns = investigation.get("error_patterns", [])

    # On conditional retry (attempt > 1), broaden filters to improve recall
    use_service_filter = kb_service if attempts == 1 else None
    use_severity_filter = severity if attempts == 1 else None

    query_parts = [description, f"service: {service}", f"severity: {severity}"]
    if error_patterns:
        query_parts.extend(error_patterns[:4])
    raw_query = " | ".join(part for part in query_parts if part)
    rewritten_query, rewrite_method = rewrite_query(raw_query)

    retriever = get_shared_retriever(cfg)
    retrieved = retriever.search(
        query=raw_query,
        top_k=5,
        service=use_service_filter,
        severity=use_severity_filter,
        incident_type=incident_type,
        date_from=date_from,
        date_to=date_to,
        strict_filter=False,
        deduplicate_docs=True,
        retrieval_mode="hybrid",
        use_reranking=cfg.enable_reranking,
        use_query_rewriting=cfg.enable_query_rewriting,
    )

    # Scan retrieved documents for prompt-injection payloads
    security_warnings = list(state.get("security_warnings", []))
    for ch in retrieved:
        security_warnings.extend(scan_text_for_injection(ch.text, source_id=ch.doc_id))

    # Optional Gemini evidence assessment on sanitized, delimiter-wrapped evidence
    llm_assessment = None
    llm_client = SentinelLLMClient(cfg)
    if llm_client.enabled and retrieved:
        wrapped_docs, _ = wrap_untrusted_evidence(
            [c.model_dump() for c in retrieved],
            text_key="text",
            id_key="doc_id",
            kind="knowledge_chunk",
        )
        parsed, _ = llm_client.generate_structured(
            system_prompt=(
                "You are SentinelAI's Knowledge Agent. Assess whether the untrusted retrieved "
                "documents provide sufficient technical evidence to diagnose the incident."
            ),
            user_prompt=f"Incident: {description[:300]}\n\n{wrapped_docs}",
            response_model=KnowledgeAssessmentLLMOutput,
        )
        if parsed is not None:
            llm_assessment = parsed.model_dump()

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    trace = list(state.get("node_trace", []))
    trace.append(
        {
            "node": "knowledge_agent",
            "status": "completed" if retrieved else "warning",
            "duration_ms": elapsed_ms,
            "summary": (
                f"Attempt {attempts}: retrieved {len(retrieved)} chunks "
                f"(reranker={retriever.reranker.name}, rewrite={rewrite_method}: "
                f"{', '.join(c.doc_id for c in retrieved[:3])})."
            ),
        }
    )

    return {
        "retrieved_docs": [c.model_dump() for c in retrieved],
        "retrieval_attempts": attempts,
        "security_warnings": list(dict.fromkeys(security_warnings)),
        "retrieval_metadata": {
            "query": raw_query,
            "rewritten_query": rewritten_query,
            "rewrite_method": rewrite_method,
            "service_filter": use_service_filter,
            "severity_filter": use_severity_filter,
            "incident_type_filter": incident_type,
            "date_from": date_from,
            "date_to": date_to,
            "fusion_method": "Reciprocal Rank Fusion (k=60)",
            "embedding_provider": retriever.vector_store.embedder.name,
            "reranker_backend": retriever.reranker.name,
            "attempt": attempts,
            "num_results": len(retrieved),
            "llm_assessment": llm_assessment,
        },
        "node_trace": trace,
    }
