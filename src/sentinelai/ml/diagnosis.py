"""Supervised ML root-cause feature classifier and transparent rule scoring.

Explicitly separates actual Scikit-learn model predictions (trained on synthetic
metric shift signatures) from deterministic rule-based log/text matching.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from sentinelai.config import Settings, get_settings
from sentinelai.data.generators import load_demo_datasets
from sentinelai.ml.anomaly_detection import detect_metric_anomalies
from sentinelai.schemas import METRIC_COLUMNS, ROOT_CAUSE_CATALOG, AnomalySummary


def extract_metric_signature_vector(summary: AnomalySummary) -> np.ndarray:
    """Convert an AnomalySummary into a fixed-length numeric feature vector."""
    deltas: list[float] = []
    peaks: list[float] = []
    breach_ratios: list[float] = []
    denom = max(1, summary.total_points)

    for col in METRIC_COLUMNS:
        base = summary.mean_baseline.get(col, 0.0)
        inc = summary.mean_incident.get(col, base)
        deltas.append(inc - base)
        peaks.append(summary.peak_metrics.get(col, 0.0))
        breach_ratios.append(summary.threshold_breaches.get(col, 0) / denom)

    return np.array(deltas + peaks + breach_ratios + [summary.anomaly_ratio], dtype=float)


_FEATURE_CACHE: dict[str, list[tuple[str, str, np.ndarray]]] = {}


class RootCauseMLClassifier:
    """Scikit-learn RandomForest classifier trained on synthetic metric signatures.

    Note: Because P0 ships with a small synthetic corpus (15 labelled incidents),
    training augments each scenario with deterministic jittered metric summaries
    so the classifier learns continuous metric-shift decision boundaries without
    memorizing incident IDs.
    """

    def __init__(self, settings: Settings | None = None, random_state: int = 42) -> None:
        self.settings = settings or get_settings()
        self.random_state = random_state
        self.model = RandomForestClassifier(
            n_estimators=60,
            max_depth=8,
            random_state=random_state,
        )
        self.classes_: list[str] = []
        self._is_fitted = False

    def _get_corpus_features(self) -> list[tuple[str, str, np.ndarray]]:
        cache_key = f"{self.settings.demo_data_dir.resolve()}::{self.random_state}"
        if cache_key in _FEATURE_CACHE:
            return _FEATURE_CACHE[cache_key]

        incidents, _, metrics_df = load_demo_datasets(self.settings, auto_seed=True)
        rows: list[tuple[str, str, np.ndarray]] = []
        for inc in incidents:
            if not inc.ground_truth_root_cause:
                continue
            sub = metrics_df[metrics_df["incident_id"] == inc.incident_id]
            if sub.empty:
                continue
            _, summary = detect_metric_anomalies(sub, random_state=self.random_state)
            rows.append(
                (inc.incident_id, inc.ground_truth_root_cause, extract_metric_signature_vector(summary))
            )
        _FEATURE_CACHE[cache_key] = rows
        return rows

    def fit_from_synthetic_corpus(self, exclude_incident_id: str | None = None) -> None:
        """Fit classifier on synthetic labelled metric shifts (optionally leave-one-out)."""
        corpus_features = self._get_corpus_features()
        rng = np.random.default_rng(self.random_state)

        x_rows: list[np.ndarray] = []
        y_labels: list[str] = []

        for inc_id, label, base_vec in corpus_features:
            if exclude_incident_id and inc_id == exclude_incident_id:
                continue
            x_rows.append(base_vec)
            y_labels.append(label)

            # Mild deterministic feature perturbation around observed metric signatures
            for _ in range(4):
                noise = rng.normal(loc=1.0, scale=0.08, size=base_vec.shape)
                x_rows.append(np.maximum(0.0, base_vec * noise))
                y_labels.append(label)

        if not x_rows:
            raise ValueError("No labelled metric samples available to train ML classifier.")

        x_mat = np.vstack(x_rows)
        self.model.fit(x_mat, y_labels)
        self.classes_ = [str(c) for c in self.model.classes_]
        self._is_fitted = True

    def predict_probabilities(self, summary: AnomalySummary) -> tuple[str | None, dict[str, float]]:
        """Return top ML predicted root cause and sorted class probabilities."""
        if not self._is_fitted:
            self.fit_from_synthetic_corpus()

        if summary.total_points == 0:
            return None, {}

        vec = extract_metric_signature_vector(summary).reshape(1, -1)
        probs = self.model.predict_proba(vec)[0]
        prob_map = {
            cls: round(float(p), 4)
            for cls, p in sorted(zip(self.classes_, probs), key=lambda x: x[1], reverse=True)
        }
        top_label = next(iter(prob_map), None)
        return top_label, prob_map


# Deterministic keyword and metric-pattern rules for local MVP reasoning
ROOT_CAUSE_RULES: dict[str, dict[str, Any]] = {
    "db_connection_pool_exhaustion": {
        "keywords": ("hikari", "connection pool", "pool exhausted", "unable to acquire jdbc", "db pool", "pgbouncer", "checkout"),
        "error_codes": ("ERR_DB_POOL_EXHAUSTED",),
        "metric_check": lambda s: s.peak_metrics.get("db_connection_utilization", 0.0) >= 80.0,
    },
    "cpu_saturation": {
        "keywords": ("cpu", "throttl", "cfs", "saturated", "high cpu", "thread pool", "adhighcpu"),
        "error_codes": ("ERR_CPU_THROTTLE",),
        "metric_check": lambda s: s.peak_metrics.get("cpu_utilization", 0.0) >= 82.0,
    },
    "memory_leak": {
        "keywords": ("oom", "oomkilled", "outofmemory", "heap", "gc pause", "memory", "137", "emailmemoryleak"),
        "error_codes": ("ERR_OOM_KILLED",),
        "metric_check": lambda s: s.peak_metrics.get("memory_utilization", 0.0) >= 82.0,
    },
    "cache_miss_storm": {
        "keywords": ("cache", "redis", "valkey", "miss storm", "stampede", "evicted_keys", "hit ratio", "ttl", "cartfailure"),
        "error_codes": ("ERR_CACHE_STAMPEDE",),
        "metric_check": lambda s: s.peak_metrics.get("db_connection_utilization", 0.0) >= 55.0 and s.peak_metrics.get("request_latency_ms", 0.0) >= 600.0,
    },
    "payment_gateway_timeout": {
        "keywords": ("payment gateway", "psp", "504", "card processor", "readtimeout", "circuitbreaker", "payment", "paymentunreachable", "paymentfailure"),
        "error_codes": ("ERR_PAYMENT_GATEWAY_504",),
        "metric_check": lambda s: s.peak_metrics.get("request_latency_ms", 0.0) >= 1400.0 and s.peak_metrics.get("http_error_rate", 0.0) >= 12.0,
    },
    "queue_backlog": {
        "keywords": ("queue", "kafka", "consumer lag", "rebalance", "backlog", "dead-letter", "dlq", "kafkaqueueproblems"),
        "error_codes": ("ERR_QUEUE_LAG_CRITICAL",),
        "metric_check": lambda s: s.peak_metrics.get("queue_length", 0.0) >= 300.0,
    },
    "slow_database_queries": {
        "keywords": ("slow query", "sequential scan", "table scan", "pg_stat", "statement timeout", "querycanceled", "unindexed"),
        "error_codes": ("ERR_SLOW_SQL_QUERY",),
        "metric_check": lambda s: s.peak_metrics.get("db_connection_utilization", 0.0) >= 50.0 and s.peak_metrics.get("request_latency_ms", 0.0) >= 900.0,
    },
    "faulty_deployment": {
        "keywords": ("release", "deployment", "rollout", "canary", "argocd", "attributeerror", "regression", "v2."),
        "error_codes": ("ERR_RELEASE_REGRESSION",),
        "metric_check": lambda s: s.peak_metrics.get("http_error_rate", 0.0) >= 20.0 and s.peak_metrics.get("request_latency_ms", 0.0) < 600.0,
    },
    "dns_resolution_failure": {
        "keywords": ("dns", "coredns", "nxdomain", "servfail", "gaierror", "name resolution", "kube-dns"),
        "error_codes": ("ERR_DNS_SERVFAIL",),
        "metric_check": lambda s: s.peak_metrics.get("http_error_rate", 0.0) >= 12.0 and s.peak_metrics.get("request_latency_ms", 0.0) >= 700.0,
    },
    "disk_pressure": {
        "keywords": ("disk", "enospc", "no space left", "diskpressure", "/var/log", "fsync", "wal"),
        "error_codes": ("ERR_ENOSPC_DISK_FULL",),
        "metric_check": lambda s: s.peak_metrics.get("queue_length", 0.0) >= 150.0,
    },
    "network_packet_loss": {
        "keywords": ("packet loss", "retransmission", "tcp", "grpc", "unavailable", "az-", "jitter", "peering"),
        "error_codes": ("ERR_NET_PACKET_LOSS",),
        "metric_check": lambda s: s.peak_metrics.get("request_latency_ms", 0.0) >= 800.0 and s.peak_metrics.get("http_error_rate", 0.0) >= 8.0,
    },
    "auth_service_failure": {
        "keywords": ("auth", "jwt", "jwks", "401", "503", "token", "signing key", "kid-"),
        "error_codes": ("ERR_AUTH_JWKS_INVALID",),
        "metric_check": lambda s: s.peak_metrics.get("http_error_rate", 0.0) >= 18.0 and s.peak_metrics.get("request_latency_ms", 0.0) < 750.0,
    },
}


def compute_rule_based_scores(
    incident_description: str,
    error_patterns: list[str],
    stack_traces: list[str],
    anomaly_summary: AnomalySummary,
) -> dict[str, float]:
    """Compute transparent deterministic rule scores for each root-cause category."""
    text_blob = " ".join(
        [incident_description] + error_patterns + stack_traces
    ).lower()

    raw_scores: dict[str, float] = {}
    for rc_key in ROOT_CAUSE_CATALOG:
        rule = ROOT_CAUSE_RULES[rc_key]
        score = 0.0

        # Keyword matches from incident text + logs
        kw_hits = sum(1 for kw in rule["keywords"] if kw in text_blob)
        score += min(0.55, kw_hits * 0.16)

        # Exact error-code match
        code_hits = sum(1 for code in rule["error_codes"] if code.lower() in text_blob)
        score += min(0.35, code_hits * 0.35)

        # Quantitative metric signature match
        if anomaly_summary.total_points > 0 and rule["metric_check"](anomaly_summary):
            score += 0.25

        raw_scores[rc_key] = round(score, 4)

    total = sum(raw_scores.values())
    if total > 0:
        return {k: round(v / total, 4) for k, v in raw_scores.items()}
    return {k: round(1.0 / len(ROOT_CAUSE_CATALOG), 4) for k in ROOT_CAUSE_CATALOG}
