"""Trace-to-log correlation, service performance aggregation, and timeline reconstruction."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from sentinelai.schemas import (
    AnomalySummary,
    CorrelatedLogTrace,
    FaultInjectionRecord,
    LogEntry,
    ServicePerformanceSummary,
    TelemetrySource,
    TimelineEvent,
    TraceSpan,
)


def _parse_iso(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        cleaned = ts.replace("Z", "+00:00")
        return datetime.fromisoformat(cleaned)
    except Exception:
        return None


def correlate_traces_and_logs(
    spans: list[TraceSpan],
    logs: list[LogEntry],
    time_window_seconds: float = 60.0,
) -> list[CorrelatedLogTrace]:
    """Correlate distributed trace spans and application logs.

    Prefers exact `trace_id` / `span_id` correlation; falls back to service +
    timestamp proximity when logs do not carry a trace identifier.
    """
    if not spans or not logs:
        return []

    spans_by_trace: dict[str, list[TraceSpan]] = defaultdict(list)
    for sp in spans:
        if sp.trace_id:
            spans_by_trace[sp.trace_id].append(sp)

    logs_by_trace: dict[str, list[LogEntry]] = defaultdict(list)
    untagged_logs: list[LogEntry] = []
    for lg in logs:
        if lg.trace_id:
            logs_by_trace[lg.trace_id].append(lg)
        else:
            untagged_logs.append(lg)

    correlated: list[CorrelatedLogTrace] = []
    matched_log_ids: set[str] = set()

    # 1. Exact trace_id correlation
    for tid, tid_logs in logs_by_trace.items():
        matching_spans = spans_by_trace.get(tid, [])
        if not matching_spans:
            continue
        for lg in tid_logs:
            matched_log_ids.add(lg.log_id)
        span_ops = sorted({f"{s.service}:{s.operation}" for s in matching_spans})
        err_msgs = [lg.message for lg in tid_logs if lg.level in ("ERROR", "FATAL", "WARN")]
        correlated.append(
            CorrelatedLogTrace(
                trace_id=tid,
                span_id=tid_logs[0].span_id or matching_spans[0].span_id,
                service=matching_spans[0].service,
                correlation_method="trace_id_exact",
                log_ids=[lg.log_id for lg in tid_logs],
                span_operations=span_ops[:6],
                error_messages=err_msgs[:4],
            )
        )

    # 2. Time-window + service correlation for logs without exact trace_id match
    for sp in spans:
        if not sp.error and sp.duration_ms < 400.0:
            continue
        sp_dt = _parse_iso(sp.start_time)
        if sp_dt is None:
            continue

        near_logs: list[LogEntry] = []
        for lg in untagged_logs:
            if lg.log_id in matched_log_ids or lg.service != sp.service:
                continue
            lg_dt = _parse_iso(lg.timestamp)
            if lg_dt is not None and abs((lg_dt - sp_dt).total_seconds()) <= time_window_seconds:
                near_logs.append(lg)

        if near_logs:
            for lg in near_logs:
                matched_log_ids.add(lg.log_id)
            correlated.append(
                CorrelatedLogTrace(
                    trace_id=sp.trace_id,
                    span_id=sp.span_id,
                    service=sp.service,
                    correlation_method="time_window_service",
                    log_ids=[lg.log_id for lg in near_logs],
                    span_operations=[f"{sp.service}:{sp.operation}"],
                    error_messages=[lg.message for lg in near_logs[:3]],
                )
            )

    return correlated


def compute_service_performance_from_telemetry(
    metrics_df: pd.DataFrame,
    spans: list[TraceSpan],
    telemetry_source: TelemetrySource,
) -> list[ServicePerformanceSummary]:
    """Aggregate per-service RPS/count, error %, latency percentiles, CPU, and memory."""
    by_service_spans: dict[str, list[TraceSpan]] = defaultdict(list)
    for sp in spans:
        by_service_spans[sp.service].append(sp)

    by_service_metrics: dict[str, pd.DataFrame] = {}
    if not metrics_df.empty and "service" in metrics_df.columns:
        for svc, grp in metrics_df.groupby("service"):
            by_service_metrics[str(svc)] = grp

    services = sorted(set(by_service_spans) | set(by_service_metrics))
    summaries: list[ServicePerformanceSummary] = []

    for svc in services:
        svc_spans = by_service_spans.get(svc, [])
        svc_df = by_service_metrics.get(svc)

        if svc_spans:
            durs = np.array([s.duration_ms for s in svc_spans], dtype=float)
            err_pct = 100.0 * sum(1 for s in svc_spans if s.error) / len(svc_spans)
            avg_lat = float(np.mean(durs))
            p95_lat = float(np.percentile(durs, 95))
            p99_lat = float(np.percentile(durs, 99))
            req_count = len(svc_spans)
        elif svc_df is not None and not svc_df.empty:
            durs = svc_df["request_latency_ms"].astype(float).to_numpy()
            err_pct = float(svc_df["http_error_rate"].astype(float).mean())
            avg_lat = float(np.mean(durs))
            p95_lat = float(np.percentile(durs, 95))
            p99_lat = float(np.percentile(durs, 99))
            req_count = int(len(svc_df))
        else:
            continue

        cpu_val = (
            round(float(svc_df["cpu_utilization"].astype(float).mean()), 2)
            if svc_df is not None and not svc_df.empty
            else None
        )
        mem_val = (
            round(float(svc_df["memory_utilization"].astype(float).mean()), 2)
            if svc_df is not None and not svc_df.empty
            else None
        )

        summaries.append(
            ServicePerformanceSummary(
                service=svc,
                request_count=req_count,
                error_rate_pct=round(err_pct, 2),
                avg_latency_ms=round(avg_lat, 2),
                p95_latency_ms=round(p95_lat, 2),
                p99_latency_ms=round(p99_lat, 2),
                cpu_utilization=cpu_val,
                memory_utilization=mem_val,
                telemetry_source=telemetry_source,
            )
        )

    summaries.sort(key=lambda s: (s.error_rate_pct, s.p95_latency_ms), reverse=True)
    return summaries


def reconstruct_incident_timeline(
    metrics_df: pd.DataFrame,
    logs: list[LogEntry],
    spans: list[TraceSpan],
    anomaly_summary: AnomalySummary,
    fault_events: list[FaultInjectionRecord] | None = None,
    service: str = "unknown-service",
    telemetry_source: TelemetrySource = "synthetic",
) -> list[TimelineEvent]:
    """Reconstruct a chronological incident timeline across telemetry signals."""
    events: list[TimelineEvent] = []

    if not metrics_df.empty and "timestamp" in metrics_df.columns:
        first_ts = str(metrics_df["timestamp"].iloc[0])
        events.append(
            TimelineEvent(
                timestamp=first_ts,
                phase="Baseline",
                event_type="baseline",
                service=service,
                severity="INFO",
                ref_id=str(metrics_df["metric_id"].iloc[0]) if "metric_id" in metrics_df.columns else "METRIC-BASE",
                summary=f"Telemetry observation window started ({len(metrics_df)} metric samples).",
                telemetry_source=telemetry_source,
            )
        )

    if anomaly_summary.anomalous_timestamps:
        events.append(
            TimelineEvent(
                timestamp=anomaly_summary.anomalous_timestamps[0],
                phase="Anomaly Onset",
                event_type="metric",
                service=service,
                severity="HIGH",
                ref_id=anomaly_summary.metric_ref_ids[0] if anomaly_summary.metric_ref_ids else "METRIC-ANOM",
                summary=(
                    f"IsolationForest detected metric anomaly onset "
                    f"({anomaly_summary.anomalous_points}/{anomaly_summary.total_points} intervals anomalous)."
                ),
                telemetry_source=telemetry_source,
            )
        )

    for fault in fault_events or []:
        events.append(
            TimelineEvent(
                timestamp=fault.triggered_at,
                phase="Fault Injected",
                event_type="fault",
                service=fault.target_service,
                severity="CRITICAL",
                ref_id=fault.fault_id,
                summary=f"[{fault.category.upper()}] {fault.description} ({fault.mechanism})",
                telemetry_source="live_otel",
            )
        )

    for sp in spans:
        if sp.error or sp.duration_ms >= 500.0:
            events.append(
                TimelineEvent(
                    timestamp=sp.start_time,
                    phase="Error Span" if sp.error else "Slow Span",
                    event_type="trace",
                    service=sp.service,
                    severity="ERROR" if sp.error else "WARN",
                    ref_id=sp.span_id[:12],
                    trace_id=sp.trace_id,
                    summary=f"Span {sp.operation} duration={sp.duration_ms:.1f}ms status={sp.status_code}",
                    telemetry_source=sp.telemetry_source,
                )
            )

    for lg in logs:
        if lg.level in ("FATAL", "ERROR", "WARN"):
            events.append(
                TimelineEvent(
                    timestamp=lg.timestamp,
                    phase=lg.level,
                    event_type="log",
                    service=lg.service,
                    severity=lg.level,
                    ref_id=lg.log_id,
                    trace_id=lg.trace_id,
                    summary=lg.message[:220],
                    telemetry_source=lg.telemetry_source,
                )
            )

    events.sort(key=lambda e: e.timestamp)
    return events[:80]
