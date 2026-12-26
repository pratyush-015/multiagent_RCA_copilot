"""Run the Day 4 reproducible 54-incident held-out benchmark with charts & error analysis."""

from __future__ import annotations

from sentinelai.config import get_settings
from sentinelai.evaluation.benchmark_runner import run_54_incident_benchmark
from sentinelai.rag.vector_store import close_local_qdrant_clients


def main() -> None:
    cfg = get_settings()
    result = run_54_incident_benchmark(settings=cfg, seed=2026, write_artifacts=True)
    close_local_qdrant_clients()

    m = result["metrics"]
    ea = result["error_analysis"]
    la = result["leakage_audit"]
    print("=== SentinelAI Day 4 Held-Out 54-Incident Benchmark ===")
    print(f"Leakage Audit   : passed={la['passed']} (violations={la['leakage_violations']}, max_jaccard={la['max_description_chunk_jaccard']})")
    print(f"Evaluated       : {result['incidents_evaluated']} / {result['incidents_total']} (train={result['train_split_size']})")
    print(f"Top-1 Accuracy  : {m['top1_root_cause_accuracy']:.2%}")
    print(f"Top-3 Accuracy  : {m['top3_root_cause_accuracy']:.2%}")
    print(f"Recall@5        : {m['retrieval_recall_at_5']:.4f}")
    print(f"MRR@5           : {m['mrr_at_5']:.4f}")
    print(f"Ctx Precision@5 : {m['context_precision_at_5']:.4f}")
    print(f"Ctx Recall@5    : {m['context_recall_at_5']:.4f}")
    print(f"P50 / P95 Lat   : {m['p50_latency_ms']:.2f} ms / {m['p95_latency_ms']:.2f} ms")
    print(f"Ragas Status    : {m['ragas_status']}")
    print(f"Errors          : wrong_top1={ea['incorrect_top1_count']}, misleading_doc={ea['misleading_top1_docs_count']}, missing_ev={ea['missing_evidence_count']}, tool_fail={ea['failed_tool_calls_count']}")
    print("Diagnosis Ablation:")
    for d in result["diagnosis_ablation"]:
        print(f"  {d['method']:14s} | Top-1={d['top1_accuracy']:.2%} | Top-3={d['top3_accuracy']:.2%}")
    print("Charts written:", len(result["charts"]))


if __name__ == "__main__":
    main()
