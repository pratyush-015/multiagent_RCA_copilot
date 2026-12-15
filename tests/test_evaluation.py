"""Unit tests for evaluation metrics and reproducible benchmark pipeline."""

from __future__ import annotations

from pathlib import Path

from sentinelai.config import Settings
from sentinelai.data.generators import generate_all_datasets
from sentinelai.evaluation.metrics import (
    compute_mrr_at_k,
    compute_recall_at_k,
    run_benchmark_evaluation,
)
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


def test_retrieval_metric_functions() -> None:
    retrieved = ["DOC-X", "RUNBOOK-DB-001", "DOC-Y", "INCIDENT-004", "DOC-Z"]
    expected = ["RUNBOOK-DB-001", "INCIDENT-004"]
    assert compute_recall_at_k(retrieved, expected, k=5) == 1.0
    assert compute_mrr_at_k(retrieved, expected, k=5) == 0.5


def test_benchmark_evaluation_generates_all_artifacts(tmp_path: Path) -> None:
    try:
        cfg = _make_settings(tmp_path)
        generate_all_datasets(cfg)
        summary = run_benchmark_evaluation(settings=cfg, write_artifacts=True)

        assert summary["benchmark_type"] == "SYNTHETIC_BENCHMARK_ONLY"
        assert summary["incidents_evaluated"] == 15
        assert summary["successful_test_cases"] == 15
        assert 0.0 <= summary["top1_root_cause_accuracy"] <= 1.0
        assert summary["top3_root_cause_accuracy"] >= summary["top1_root_cause_accuracy"]
        assert summary["retrieval_recall_at_5"] > 0.5
        assert summary["mrr_at_5"] > 0.5

        for filename in (
            "evaluation_results.json",
            "evaluation_report.md",
            "resume_metrics.json",
            "resume_bullets.md",
        ):
            assert (cfg.artifacts_dir / filename).exists()
    finally:
        close_local_qdrant_clients()
