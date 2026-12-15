"""Isolation Forest and statistical threshold anomaly detection on service metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from sentinelai.schemas import METRIC_COLUMNS, AnomalySummary

STATISTICAL_THRESHOLDS: dict[str, float] = {
    "cpu_utilization": 85.0,
    "memory_utilization": 85.0,
    "request_latency_ms": 400.0,
    "http_error_rate": 3.0,
    "db_connection_utilization": 80.0,
    "queue_length": 100.0,
}


def detect_metric_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.25,
    random_state: int = 42,
) -> tuple[pd.DataFrame, AnomalySummary]:
    """Run Isolation Forest and statistical thresholds over metric time series.

    Fits a StandardScaler + IsolationForest on the baseline slice (first half of
    observations when available, or full frame otherwise) and scores every row.
    Returns the enriched DataFrame alongside a structured AnomalySummary.
    """
    if df.empty:
        empty_summary = AnomalySummary(
            total_points=0,
            anomalous_points=0,
            anomaly_ratio=0.0,
            model_name="IsolationForest",
            threshold_breaches={col: 0 for col in METRIC_COLUMNS},
            peak_metrics={},
            mean_baseline={},
            mean_incident={},
            anomalous_timestamps=[],
            metric_ref_ids=[],
        )
        return df.copy(), empty_summary

    work = df.copy().sort_values("timestamp").reset_index(drop=True)
    missing_cols = [c for c in METRIC_COLUMNS if c not in work.columns]
    if missing_cols:
        raise ValueError(f"Metric DataFrame missing required columns: {missing_cols}")

    features = work[METRIC_COLUMNS].astype(float).to_numpy()
    scaler = StandardScaler()

    # Fit on early baseline window if we have enough samples, else full series
    split_idx = max(10, len(work) // 2) if len(work) >= 20 else len(work)
    baseline_slice = features[:split_idx]
    scaler.fit(baseline_slice)
    scaled_all = scaler.transform(features)
    scaled_baseline = scaler.transform(baseline_slice)

    # Fit IsolationForest on baseline with small contamination to detect shifts cleanly
    iso = IsolationForest(
        n_estimators=60,
        contamination=0.05 if len(work) >= 20 else min(0.45, contamination),
        random_state=random_state,
    )
    iso.fit(scaled_baseline)

    preds = iso.predict(scaled_all)  # -1 = anomaly, 1 = normal
    scores = iso.decision_function(scaled_all)  # lower => more anomalous

    # Combine Isolation Forest prediction with z-score (>3.0 vs baseline) safety guard
    z_max = np.abs(scaled_all).max(axis=1)
    is_anomaly = (preds == -1) | (z_max > 3.2)

    work["is_anomaly_iforest"] = preds == -1
    work["iforest_score"] = np.round(scores, 4)
    work["is_anomaly"] = is_anomaly

    breaches: dict[str, int] = {}
    peaks: dict[str, float] = {}
    mean_base: dict[str, float] = {}
    mean_inc: dict[str, float] = {}

    normal_mask = ~work["is_anomaly"]
    anom_mask = work["is_anomaly"]

    for col in METRIC_COLUMNS:
        thresh = STATISTICAL_THRESHOLDS[col]
        breaches[col] = int((work[col] > thresh).sum())
        peaks[col] = round(float(work[col].max()), 2)
        mean_base[col] = round(
            float(work.loc[normal_mask, col].mean())
            if normal_mask.any()
            else float(work[col].iloc[:split_idx].mean()),
            2,
        )
        mean_inc[col] = round(
            float(work.loc[anom_mask, col].mean())
            if anom_mask.any()
            else float(work[col].mean()),
            2,
        )

    anom_rows = work[work["is_anomaly"]]
    anom_timestamps = anom_rows["timestamp"].astype(str).tolist()
    metric_refs = (
        anom_rows["metric_id"].astype(str).tolist()[:8]
        if "metric_id" in anom_rows.columns
        else []
    )

    summary = AnomalySummary(
        total_points=int(len(work)),
        anomalous_points=int(anom_mask.sum()),
        anomaly_ratio=round(float(anom_mask.mean()), 4),
        model_name="IsolationForest",
        threshold_breaches=breaches,
        peak_metrics=peaks,
        mean_baseline=mean_base,
        mean_incident=mean_inc,
        anomalous_timestamps=anom_timestamps,
        metric_ref_ids=metric_refs,
    )
    return work, summary
