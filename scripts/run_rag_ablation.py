"""Run the Day 2 5-way RAG ablation experiment and write artifacts."""

from __future__ import annotations

from sentinelai.config import get_settings
from sentinelai.data.generators import generate_all_datasets
from sentinelai.evaluation.rag_ablation import run_rag_ablation
from sentinelai.rag.vector_store import close_local_qdrant_clients


def main() -> None:
    cfg = get_settings()
    generate_all_datasets(cfg)
    report = run_rag_ablation(settings=cfg, force_reindex=True, write_artifacts=True)
    close_local_qdrant_clients()

    print("=== SentinelAI RAG Ablation Results (Synthetic Benchmark) ===")
    print(f"Embedder: {report['embedder_backend']} | Reranker: {report['reranker_backend']}")
    print(f"Chunks  : {report['corpus_chunks']} | Queries: {report['queries_evaluated']}")
    for m in report["methods"]:
        print(
            f"  {m['name']:22s} | Recall@5={m['recall_at_5']:.4f} | "
            f"MRR@5={m['mrr_at_5']:.4f} | median={m['median_latency_ms']:.2f}ms | "
            f"p95={m['p95_latency_ms']:.2f}ms"
        )
    print(f"Note: {report['interpretation_note']}")
    print(f"Artifacts written to: {cfg.artifacts_dir}")


if __name__ == "__main__":
    main()
