"""Run reproducible evaluation across all synthetic incidents and generate artifacts."""

from __future__ import annotations

from sentinelai.config import get_settings
from sentinelai.data.generators import generate_all_datasets
from sentinelai.evaluation.metrics import run_benchmark_evaluation
from sentinelai.rag.hybrid_search import HybridRetriever
from sentinelai.rag.vector_store import close_local_qdrant_clients


def main() -> None:
    settings = get_settings()
    generate_all_datasets(settings=settings)
    HybridRetriever(settings=settings, force_reindex=True)

    summary = run_benchmark_evaluation(settings=settings, write_artifacts=True)
    close_local_qdrant_clients()

    print("=== SentinelAI Evaluation Summary (Synthetic Benchmark) ===")
    print(f"Incidents evaluated : {summary['incidents_evaluated']} / {summary['incidents_total']}")
    print(f"Successful cases    : {summary['successful_test_cases']}")
    print(f"Top-1 Accuracy      : {summary['top1_root_cause_accuracy']:.2%}")
    print(f"Top-3 Accuracy      : {summary['top3_root_cause_accuracy']:.2%}")
    print(f"ML-Only Top-1 (LOO) : {summary['ml_only_leave_one_out_top1_accuracy']:.2%}")
    print(f"Retrieval Recall@5  : {summary['retrieval_recall_at_5']:.4f}")
    print(f"MRR@5               : {summary['mrr_at_5']:.4f}")
    print(f"Median Latency      : {summary['median_investigation_latency_ms']:.2f} ms")
    print(f"P95 Latency         : {summary['p95_investigation_latency_ms']:.2f} ms")
    print(f"Artifacts written to: {settings.artifacts_dir}")


if __name__ == "__main__":
    main()
