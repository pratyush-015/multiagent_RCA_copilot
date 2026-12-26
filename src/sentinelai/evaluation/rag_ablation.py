"""Day 2: Reproducible 5-way RAG ablation benchmark (Recall@5, MRR@5, Latency)."""

from __future__ import annotations

import json
import statistics
import time
from datetime import datetime, timezone
from typing import Any

from sentinelai.config import Settings, get_settings
from sentinelai.data.generators import load_demo_datasets
from sentinelai.evaluation.metrics import compute_mrr_at_k, compute_recall_at_k, _percentile
from sentinelai.rag.hybrid_search import HybridRetriever

ABLATION_CONFIGS: list[dict[str, Any]] = [
    {
        "name": "dense_only",
        "label": "Basic Dense Vector RAG",
        "retrieval_mode": "dense",
        "use_reranking": False,
        "use_query_rewriting": False,
    },
    {
        "name": "bm25_only",
        "label": "BM25 Keyword Search",
        "retrieval_mode": "bm25",
        "use_reranking": False,
        "use_query_rewriting": False,
    },
    {
        "name": "hybrid_rrf",
        "label": "Hybrid RAG (Dense + BM25 + RRF)",
        "retrieval_mode": "hybrid",
        "use_reranking": False,
        "use_query_rewriting": False,
    },
    {
        "name": "hybrid_rerank",
        "label": "Hybrid RAG + Reranking",
        "retrieval_mode": "hybrid",
        "use_reranking": True,
        "use_query_rewriting": False,
    },
    {
        "name": "hybrid_rewrite_rerank",
        "label": "Hybrid RAG + Query Rewriting + Reranking",
        "retrieval_mode": "hybrid",
        "use_reranking": True,
        "use_query_rewriting": True,
    },
]


def run_rag_ablation(
    settings: Settings | None = None,
    force_reindex: bool = True,
    write_artifacts: bool = True,
) -> dict[str, Any]:
    """Compare all 5 retrieval configurations on the exact same incident benchmark.

    Uses raw incident descriptions without metadata-filter shortcuts so differences
    between dense, sparse, fusion, rewriting, and reranking are fairly measured.
    """
    cfg = settings or get_settings()
    cfg.ensure_directories()

    incidents, _, _ = load_demo_datasets(cfg, auto_seed=True)
    retriever = HybridRetriever(settings=cfg, force_reindex=force_reindex)

    embedder_name = retriever.vector_store.embedder.name
    reranker_name = retriever.reranker.name

    summaries: list[dict[str, Any]] = []
    for spec in ABLATION_CONFIGS:
        recalls: list[float] = []
        mrrs: list[float] = []
        latencies: list[float] = []
        per_query: list[dict[str, Any]] = []

        for inc in incidents:
            t0 = time.perf_counter()
            hits = retriever.search(
                query=inc.description,
                top_k=5,
                strict_filter=False,
                deduplicate_docs=True,
                retrieval_mode=spec["retrieval_mode"],
                use_reranking=spec["use_reranking"],
                use_query_rewriting=spec["use_query_rewriting"],
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            retrieved_ids = [h.doc_id for h in hits]
            rec5 = compute_recall_at_k(retrieved_ids, inc.expected_doc_ids, k=5)
            mrr5 = compute_mrr_at_k(retrieved_ids, inc.expected_doc_ids, k=5)

            recalls.append(rec5)
            mrrs.append(mrr5)
            latencies.append(elapsed_ms)
            per_query.append(
                {
                    "incident_id": inc.incident_id,
                    "expected_doc_ids": inc.expected_doc_ids,
                    "retrieved_doc_ids": retrieved_ids,
                    "recall_at_5": round(rec5, 4),
                    "mrr_at_5": round(mrr5, 4),
                    "latency_ms": round(elapsed_ms, 2),
                }
            )

        summaries.append(
            {
                "name": spec["name"],
                "label": spec["label"],
                "retrieval_mode": spec["retrieval_mode"],
                "use_reranking": spec["use_reranking"],
                "use_query_rewriting": spec["use_query_rewriting"],
                "recall_at_5": round(statistics.mean(recalls), 4),
                "mrr_at_5": round(statistics.mean(mrrs), 4),
                "median_latency_ms": round(statistics.median(latencies), 2),
                "p95_latency_ms": round(_percentile(latencies, 0.95), 2),
                "queries_evaluated": len(incidents),
                "per_query": per_query,
            }
        )

    best_mrr = max((s["mrr_at_5"] for s in summaries), default=0.0)
    top_methods = [s["name"] for s in summaries if s["mrr_at_5"] == best_mrr]

    report: dict[str, Any] = {
        "benchmark_type": "SYNTHETIC_RAG_ABLATION_BENCHMARK",
        "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "embedder_backend": embedder_name,
        "reranker_backend": reranker_name,
        "corpus_chunks": len(retriever.chunks),
        "queries_evaluated": len(incidents),
        "metadata_filters_applied": False,
        "top_mrr_methods": top_methods,
        "interpretation_note": (
            f"Measured on {len(incidents)} synthetic incident descriptions (no service/severity filter shortcut). "
            f"Highest MRR@5 ({best_mrr:.4f}) achieved by: {', '.join(top_methods)}. "
            "No superiority claim is made beyond these measured benchmark values."
        ),
        "methods": summaries,
    }

    if write_artifacts:
        (cfg.artifacts_dir / "rag_ablation_results.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        rows = [
            f"| {m['label']} | `{m['name']}` | {m['recall_at_5']:.4f} | {m['mrr_at_5']:.4f} | "
            f"{m['median_latency_ms']:.2f} | {m['p95_latency_ms']:.2f} |"
            for m in summaries
        ]
        md = f"""# SentinelAI RAG Ablation Report (Synthetic Benchmark)

- **Evaluated At:** {report['evaluated_at']}
- **Embedder Backend:** `{embedder_name}`
- **Reranker Backend:** `{reranker_name}`
- **Indexed Deduplicated Chunks:** {report['corpus_chunks']} (contextual headers enabled: `{cfg.enable_contextual_chunking}`)
- **Queries Evaluated:** {report['queries_evaluated']} (raw incident descriptions, no metadata filter shortcut)

## Comparison Table

| Method | Config Key | Recall@5 | MRR@5 | Median Latency (ms) | P95 Latency (ms) |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(rows)}

## Objective Interpretation

{report['interpretation_note']}
"""
        (cfg.artifacts_dir / "rag_ablation_report.md").write_text(md, encoding="utf-8")

    return report
