"""Unit tests for Day 4 54-incident benchmark, leakage audit, context metrics, and Ragas adapter."""

from __future__ import annotations

from pathlib import Path

from sentinelai.config import Settings
from sentinelai.data.benchmark_generator import generate_benchmark_dataset, load_benchmark_dataset
from sentinelai.data.generators import generate_all_datasets
from sentinelai.evaluation.benchmark_runner import run_54_incident_benchmark
from sentinelai.evaluation.ragas_adapter import (
    audit_benchmark_leakage,
    compute_context_precision_at_k,
    compute_context_recall_at_k,
    try_evaluate_with_ragas,
)
from sentinelai.rag.vector_store import close_local_qdrant_clients


def _make_settings(tmp_path: Path) -> Settings:
    cfg = Settings(
        qdrant_path=tmp_path / "qdrant",
        data_dir=tmp_path / "data",
        demo_data_dir=tmp_path / "data" / "demo",
        live_data_dir=tmp_path / "data" / "live",
        knowledge_dir=tmp_path / "data" / "knowledge",
        artifacts_dir=tmp_path / "artifacts",
        approvals_file=tmp_path / "data" / "approvals.json",
        state_db_path=tmp_path / "data" / "sentinel_state.db",
        embedding_model="deterministic-hash",
        reranker_model="lexical",
        gemini_api_key="",
        openai_api_key="",
    )
    cfg.ensure_directories()
    return cfg


def test_benchmark_has_54_incidents_with_mixed_origins(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    meta = generate_benchmark_dataset(cfg, seed=2026)
    assert meta["incidents_count"] == 54
    incidents, _, metrics_df = load_benchmark_dataset(cfg)
    assert len(incidents) == 54
    origins = {i["origin"] for i in incidents}
    assert origins == {"synthetic_controlled", "public_postmortem_inspired"}
    assert sum(1 for i in incidents if i["origin"] == "synthetic_controlled") == 36
    assert sum(1 for i in incidents if i["origin"] == "public_postmortem_inspired") == 18
    assert not metrics_df.empty


def test_context_metrics_and_leakage_audit() -> None:
    cp = compute_context_precision_at_k(
        retrieved_doc_ids=["WRONG", "RUNBOOK-DB-001", "TECHDOC-DB-001"],
        expected_doc_ids=["RUNBOOK-DB-001", "TECHDOC-DB-001"],
        k=3,
    )
    cr = compute_context_recall_at_k(
        retrieved_doc_ids=["WRONG", "RUNBOOK-DB-001"],
        expected_doc_ids=["RUNBOOK-DB-001", "TECHDOC-DB-001"],
        k=5,
    )
    assert 0.5 < cp < 0.7
    assert cr == 0.5

    class _DummyChunk:
        def __init__(self, doc_id: str, text: str) -> None:
            self.doc_id = doc_id
            self.text = text

    audit = audit_benchmark_leakage(
        eval_incidents=[{"incident_id": "BENCH-1", "description": "alpha beta gamma delta"}],
        train_incident_ids={"TRAIN-1"},
        indexed_chunks=[_DummyChunk("BENCH-1", "alpha beta gamma delta")],
    )
    assert audit["passed"] is False
    assert audit["leakage_violations"] >= 2


def test_ragas_adapter_honest_when_unavailable(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    out = try_evaluate_with_ragas([], cfg)
    assert out["ragas_executed"] is False
    assert out["faithfulness"] == "NOT_EVALUATED"
    assert out["answer_relevance"] == "NOT_EVALUATED"


def test_full_54_benchmark_runner_and_artifacts(tmp_path: Path) -> None:
    try:
        cfg = _make_settings(tmp_path)
        generate_all_datasets(cfg)
        result = run_54_incident_benchmark(settings=cfg, seed=2026, write_artifacts=True)

        assert result["incidents_evaluated"] == 54
        assert result["leakage_audit"]["passed"] is True
        assert (cfg.artifacts_dir / "benchmark_results_54.json").exists()
        assert (cfg.artifacts_dir / "benchmark_report_54.md").exists()
        assert (cfg.artifacts_dir / "benchmark_error_analysis.md").exists()
        assert len(result["charts"]) == 3
        for p in result["charts"]:
            assert Path(p).exists()
    finally:
        close_local_qdrant_clients()
