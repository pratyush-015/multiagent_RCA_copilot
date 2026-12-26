"""Node B: Investigation Agent — queries synthetic or live OTel/Prometheus telemetry."""

from __future__ import annotations

import time
from typing import Any

from sentinelai.config import Settings, get_settings
from sentinelai.ml.anomaly_detection import detect_metric_anomalies
from sentinelai.ml.diagnosis import RootCauseMLClassifier
from sentinelai.schemas import InvestigationEvidence, InvestigationState, TelemetrySource, TraceSpan
from sentinelai.security.prompt_guard import scan_text_for_injection
from sentinelai.telemetry.correlation import (
    compute_service_performance_from_telemetry,
    correlate_traces_and_logs,
    reconstruct_incident_timeline,
)
from sentinelai.telemetry.fault_injector import load_fault_events
from sentinelai.telemetry.otel_traces import ingest_live_traces
from sentinelai.telemetry.prometheus_adapter import PrometheusClient
from sentinelai.tools.log_query import extract_error_patterns_and_traces, query_logs
from sentinelai.tools.metrics_query import query_metrics

_ML_CLASSIFIER_CACHE: dict[str, RootCauseMLClassifier] = {}


def _get_ml_classifier(settings: Settings, exclude_incident_id: str | None = None) -> RootCauseMLClassifier:
    """Return a cached or leave-one-out ML classifier without mutating shared models."""
    if exclude_incident_id:
        clf = RootCauseMLClassifier(settings=settings)
        clf.fit_from_synthetic_corpus(exclude_incident_id=exclude_incident_id)
        return clf

    key = str(settings.demo_data_dir.resolve())
    if key not in _ML_CLASSIFIER_CACHE:
        clf = RootCauseMLClassifier(settings=settings)
        clf.fit_from_synthetic_corpus()
        _ML_CLASSIFIER_CACHE[key] = clf
    return _ML_CLASSIFIER_CACHE[key]


def run_investigation_node(
    state: InvestigationState,
    settings: Settings | None = None,
    leave_one_out_eval: bool = False,
) -> dict[str, Any]:
    """LangGraph Node B: Query logs, metrics, and traces; run Isolation Forest & ML classifier."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    triage = state["triage"]
    incident_id = triage["incident_id"]
    service = triage["affected_service"]
    description = state.get("incident_description", "")
    telemetry_source: TelemetrySource = state.get("telemetry_source") or cfg.telemetry_source  # type: ignore[assignment]
    attempts = int(state.get("investigation_attempts", 0)) + 1
    selected_tools = list(triage.get("selected_tools") or ["logs", "metrics", "traces"])
    # On conditional retry (attempt > 1), broaden tool scope automatically
    if attempts > 1:
        selected_tools = ["logs", "metrics", "traces"]

    notes: list[str] = []
    spans: list[TraceSpan] = []
    security_warnings = list(state.get("security_warnings", []))

    if telemetry_source == "live_otel":
        logs = query_logs(
            incident_id=incident_id,
            service=service,
            settings=cfg,
            telemetry_source="live_otel",
        )
        if not logs:
            logs = query_logs(
                incident_id=incident_id,
                service=None,
                settings=cfg,
                telemetry_source="live_otel",
            )
            if logs:
                notes.append(
                    f"No live logs filtered strictly to service={service}; "
                    f"included {len(logs)} live OTel Demo logs across services."
                )

        spans = ingest_live_traces(settings=cfg, service=service, limit=100)
        if not spans:
            spans = ingest_live_traces(settings=cfg, service=None, limit=100)

        metrics_df = query_metrics(
            incident_id=incident_id,
            service=service,
            settings=cfg,
            telemetry_source="live_otel",
        )
        if metrics_df.empty:
            metrics_df = query_metrics(
                incident_id=incident_id,
                service=None,
                settings=cfg,
                telemetry_source="live_otel",
            )
            if not metrics_df.empty:
                notes.append(
                    f"Queried aggregate live Prometheus metrics across OTel Demo services (no isolated series for {service})."
                )
        fault_events = load_fault_events(cfg)
    else:
        logs = query_logs(incident_id=incident_id, settings=cfg, telemetry_source="synthetic")
        if not logs:
            logs = query_logs(service=service, settings=cfg, limit=25, telemetry_source="synthetic")
            notes.append(
                f"No exact logs found for incident_id={incident_id}; "
                f"inspected {len(logs)} synthetic logs for service={service}."
            )

        metrics_df = query_metrics(
            incident_id=incident_id, settings=cfg, telemetry_source="synthetic"
        )
        if metrics_df.empty:
            metrics_df = query_metrics(service=service, settings=cfg, telemetry_source="synthetic")
            if not metrics_df.empty:
                metrics_df = metrics_df.tail(60).reset_index(drop=True)
                notes.append(
                    f"No exact metrics for incident_id={incident_id}; "
                    f"analyzed synthetic baseline/incident window for service={service}."
                )
            else:
                notes.append(
                    f"No metric time series found for incident_id={incident_id} or service={service}."
                )
        fault_events = []

    error_patterns, stack_traces, log_refs = extract_error_patterns_and_traces(logs)

    # Scan ingested logs for prompt-injection attempts (treat logs as untrusted data)
    for lg in logs:
        security_warnings.extend(scan_text_for_injection(lg.message, source_id=lg.log_id))

    # Enrich error patterns with failing/slow OTel trace spans when investigating live telemetry
    for sp in spans:
        if sp.error or sp.duration_ms >= 1000.0:
            tag = "ERROR" if sp.error else "SLOW"
            error_patterns.append(
                f"[SPAN-{sp.span_id[:8]}] {tag} {sp.service}:{sp.operation} ({sp.duration_ms:.1f}ms)"
            )
            log_refs.append(f"SPAN-{sp.span_id[:8]}")

    _, anomaly_summary = detect_metric_anomalies(metrics_df, random_state=cfg.random_seed)

    # ML classification purely from numeric metric anomaly features
    exclude_id = incident_id if leave_one_out_eval else None
    clf = _get_ml_classifier(cfg, exclude_incident_id=exclude_id)
    ml_pred, ml_probs = clf.predict_probabilities(anomaly_summary)

    correlated_traces = correlate_traces_and_logs(spans, logs)
    timeline_events = reconstruct_incident_timeline(
        metrics_df=metrics_df,
        logs=logs,
        spans=spans,
        anomaly_summary=anomaly_summary,
        fault_events=fault_events,
        service=service,
        telemetry_source=telemetry_source,
    )

    service_perf = []
    if telemetry_source == "live_otel":
        service_perf = PrometheusClient(cfg.prometheus_url).query_service_performance()
    if not service_perf:
        service_perf = compute_service_performance_from_telemetry(
            metrics_df=metrics_df,
            spans=spans,
            telemetry_source=telemetry_source,
        )

    if not logs and anomaly_summary.total_points == 0 and not spans:
        notes.append(
            f"Insufficient telemetry ({telemetry_source}) for description '{description[:60]}': no logs, spans, or metrics matched."
        )

    evidence = InvestigationEvidence(
        telemetry_source=telemetry_source,
        matched_logs=logs,
        error_patterns=error_patterns,
        stack_traces=stack_traces,
        anomaly_summary=anomaly_summary,
        ml_predicted_root_cause=ml_pred,
        ml_class_probabilities=ml_probs,
        log_ref_ids=list(dict.fromkeys(log_refs)),
        metric_ref_ids=anomaly_summary.metric_ref_ids,
        trace_spans=spans[:60],
        correlated_traces=correlated_traces[:30],
        timeline_events=timeline_events,
        service_performance=service_perf,
        investigation_notes=notes,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    trace = list(state.get("node_trace", []))
    trace.append(
        {
            "node": "investigation_agent",
            "status": "completed" if (logs or anomaly_summary.total_points > 0 or spans) else "warning",
            "duration_ms": elapsed_ms,
            "summary": (
                f"[{telemetry_source}] Inspected {len(logs)} logs, {len(spans)} spans, "
                f"{anomaly_summary.total_points} metric points ({anomaly_summary.anomalous_points} anomalies); "
                f"correlated={len(correlated_traces)}; ML top={ml_pred}."
            ),
        }
    )

    return {
        "investigation": evidence.model_dump(),
        "investigation_attempts": attempts,
        "security_warnings": list(dict.fromkeys(security_warnings)),
        "node_trace": trace,
    }
