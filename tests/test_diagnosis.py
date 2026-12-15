"""Unit tests for Isolation Forest anomaly detection, ML classifier, and rule diagnosis."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from sentinelai.config import Settings
from sentinelai.data.generators import generate_all_datasets
from sentinelai.ml.anomaly_detection import detect_metric_anomalies
from sentinelai.ml.diagnosis import RootCauseMLClassifier, compute_rule_based_scores
from sentinelai.schemas import ROOT_CAUSE_CATALOG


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


def test_isolation_forest_detects_checkout_anomalies(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    generate_all_datasets(cfg)
    metrics_df = pd.read_csv(cfg.demo_data_dir / "metrics.csv")
    checkout_df = metrics_df[metrics_df["incident_id"] == "INC-DEMO-001"]

    enriched, summary = detect_metric_anomalies(checkout_df, random_state=42)

    assert summary.total_points == 60
    assert summary.anomalous_points > 5
    assert summary.peak_metrics["db_connection_utilization"] >= 85.0
    assert summary.peak_metrics["request_latency_ms"] >= 1000.0
    assert "is_anomaly" in enriched.columns


def test_empty_metrics_handled_gracefully() -> None:
    empty_df = pd.DataFrame(
        columns=[
            "metric_id",
            "incident_id",
            "timestamp",
            "service",
            "cpu_utilization",
            "memory_utilization",
            "request_latency_ms",
            "http_error_rate",
            "db_connection_utilization",
            "queue_length",
        ]
    )
    enriched, summary = detect_metric_anomalies(empty_df)
    assert enriched.empty
    assert summary.total_points == 0
    assert summary.anomalous_points == 0


def test_ml_classifier_and_rule_scores(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    generate_all_datasets(cfg)
    metrics_df = pd.read_csv(cfg.demo_data_dir / "metrics.csv")

    clf = RootCauseMLClassifier(settings=cfg)
    clf.fit_from_synthetic_corpus()

    checkout_df = metrics_df[metrics_df["incident_id"] == "INC-DEMO-001"]
    _, summary = detect_metric_anomalies(checkout_df)
    pred, probs = clf.predict_probabilities(summary)

    assert pred in ROOT_CAUSE_CATALOG
    assert pytest.approx(sum(probs.values()), abs=0.02) == 1.0

    rule_scores = compute_rule_based_scores(
        incident_description="Checkout service latency spike with HikariPool connection wait timeout",
        error_patterns=["ERR_DB_POOL_EXHAUSTED"],
        stack_traces=[],
        anomaly_summary=summary,
    )
    assert max(rule_scores, key=rule_scores.get) == "db_connection_pool_exhaustion"
