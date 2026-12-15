"""Unit tests for Day 1 live OpenTelemetry ingestion, correlation, timeline, and fault injection."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from sentinelai.agents.graph import run_investigation
from sentinelai.config import Settings
from sentinelai.data.generators import generate_all_datasets
from sentinelai.rag.vector_store import close_local_qdrant_clients
from sentinelai.schemas import AnomalySummary, LogEntry, TraceSpan
from sentinelai.telemetry.correlation import (
    compute_service_performance_from_telemetry,
    correlate_traces_and_logs,
    reconstruct_incident_timeline,
)
from sentinelai.telemetry.fault_injector import (
    clear_all_faults,
    load_fault_events,
    trigger_fault_scenario,
)
from sentinelai.telemetry.log_adapter import OTLPJsonLogAdapter
from sentinelai.telemetry.otel_traces import OTLPJsonTraceAdapter
from sentinelai.telemetry.prometheus_adapter import PrometheusClient


def _make_settings(tmp_path: Path) -> Settings:
    flagd_dir = tmp_path / "otel-demo" / "src" / "flagd"
    flagd_dir.mkdir(parents=True, exist_ok=True)
    flagd_file = flagd_dir / "demo.flagd.json"
    flagd_file.write_text(
        json.dumps(
            {
                "flags": {
                    "adHighCpu": {"defaultVariant": "off"},
                    "paymentUnreachable": {"defaultVariant": "off"},
                    "intlShippingSlowdown": {"defaultVariant": "off"},
                    "productCatalogFailure": {"defaultVariant": "off"},
                }
            }
        ),
        encoding="utf-8",
    )

    cfg = Settings(
        qdrant_path=tmp_path / "qdrant",
        data_dir=tmp_path / "data",
        demo_data_dir=tmp_path / "data" / "demo",
        live_data_dir=tmp_path / "data" / "live",
        knowledge_dir=tmp_path / "data" / "knowledge",
        artifacts_dir=tmp_path / "artifacts",
        approvals_file=tmp_path / "data" / "approvals.json",
        live_traces_file=tmp_path / "data" / "live" / "otel_traces.jsonl",
        live_logs_file=tmp_path / "data" / "live" / "otel_logs.jsonl",
        fault_events_file=tmp_path / "data" / "live" / "fault_events.json",
        flagd_config_path=flagd_file,
        embedding_model="deterministic-hash",
    )
    cfg.ensure_directories()
    return cfg


def test_otlp_trace_and_log_ingestion_and_correlation(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    span_id = "00f067aa0ba902b7"

    otlp_trace_batch = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [{"key": "service.name", "value": {"stringValue": "payment"}}]
                },
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": trace_id,
                                "spanId": span_id,
                                "name": "grpc.oteldemo.PaymentService/Charge",
                                "startTimeUnixNano": "1765700000000000000",
                                "endTimeUnixNano": "1765700002500000000",
                                "status": {"code": "STATUS_CODE_ERROR"},
                                "attributes": [{"key": "error", "value": {"boolValue": True}}],
                            }
                        ]
                    }
                ],
            }
        ]
    }
    cfg.live_traces_file.write_text(json.dumps(otlp_trace_batch) + "\n", encoding="utf-8")

    otlp_log_batch = {
        "resourceLogs": [
            {
                "resource": {
                    "attributes": [{"key": "service.name", "value": {"stringValue": "payment"}}]
                },
                "scopeLogs": [
                    {
                        "logRecords": [
                            {
                                "timeUnixNano": "1765700001000000000",
                                "severityText": "ERROR",
                                "body": {"stringValue": "Payment service unreachable timeout 504"},
                                "traceId": trace_id,
                                "spanId": span_id,
                            }
                        ]
                    }
                ],
            }
        ]
    }
    cfg.live_logs_file.write_text(json.dumps(otlp_log_batch) + "\n", encoding="utf-8")

    spans = OTLPJsonTraceAdapter(cfg.live_traces_file).parse_lines()
    logs = OTLPJsonLogAdapter(cfg.live_logs_file).parse_lines()

    assert len(spans) == 1
    assert spans[0].error is True
    assert spans[0].duration_ms == 2500.0
    assert spans[0].telemetry_source == "live_otel"

    assert len(logs) == 1
    assert logs[0].trace_id == trace_id
    assert logs[0].telemetry_source == "live_otel"

    correlated = correlate_traces_and_logs(spans, logs)
    assert len(correlated) == 1
    assert correlated[0].correlation_method == "trace_id_exact"
    assert correlated[0].trace_id == trace_id


def test_timeline_and_service_performance_reconstruction(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    fault = trigger_fault_scenario("payment_service_failure", settings=cfg)

    df = pd.DataFrame(
        [
            {
                "metric_id": "LIVE-METRIC-001",
                "timestamp": "2026-12-15T00:00:00Z",
                "service": "payment",
                "cpu_utilization": 22.0,
                "memory_utilization": 40.0,
                "request_latency_ms": 1800.0,
                "http_error_rate": 45.0,
                "db_connection_utilization": 10.0,
                "queue_length": 5.0,
            }
        ]
    )
    spans = [
        TraceSpan(
            trace_id="abc123",
            span_id="def456",
            service="payment",
            operation="Charge",
            start_time="2026-12-15T00:01:00Z",
            duration_ms=1950.0,
            status_code="ERROR",
            error=True,
        )
    ]
    logs = [
        LogEntry(
            log_id="LIVE-LOG-001",
            incident_id="INC-LIVE-001",
            timestamp="2026-12-15T00:01:05Z",
            service="payment",
            level="ERROR",
            message="Payment unreachable",
            trace_id="abc123",
            telemetry_source="live_otel",
        )
    ]
    summary = AnomalySummary(
        total_points=1,
        anomalous_points=1,
        anomaly_ratio=1.0,
        anomalous_timestamps=["2026-12-15T00:00:30Z"],
        metric_ref_ids=["LIVE-METRIC-001"],
    )

    perf = compute_service_performance_from_telemetry(df, spans, "live_otel")
    assert len(perf) == 1
    assert perf[0].service == "payment"
    assert perf[0].error_rate_pct == 100.0

    timeline = reconstruct_incident_timeline(
        metrics_df=df,
        logs=logs,
        spans=spans,
        anomaly_summary=summary,
        fault_events=[fault],
        service="payment",
        telemetry_source="live_otel",
    )
    event_types = {e.event_type for e in timeline}
    assert {"baseline", "metric", "fault", "trace", "log"} <= event_types


def test_fault_injection_updates_flagd_and_clears(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    rec = trigger_fault_scenario("cpu_saturation", settings=cfg)
    assert "flagd:adHighCpu=on" in rec.mechanism
    flag_data = json.loads(cfg.flagd_config_path.read_text(encoding="utf-8"))
    assert flag_data["flags"]["adHighCpu"]["defaultVariant"] == "on"
    assert len(load_fault_events(cfg)) == 1

    reset_count = clear_all_faults(settings=cfg)
    assert reset_count == 1
    flag_data_after = json.loads(cfg.flagd_config_path.read_text(encoding="utf-8"))
    assert flag_data_after["flags"]["adHighCpu"]["defaultVariant"] == "off"


def test_prometheus_client_graceful_when_offline() -> None:
    client = PrometheusClient(base_url="http://127.0.0.1:59999", timeout=0.5)
    assert client.is_available() is False
    assert client.list_services() == []
    assert client.query_service_metrics_df().empty


def test_live_otel_langgraph_investigation_end_to_end(tmp_path: Path) -> None:
    try:
        cfg = _make_settings(tmp_path)
        generate_all_datasets(cfg)

        trace_id = "aaaa1111bbbb2222cccc3333dddd4444"
        cfg.live_traces_file.write_text(
            json.dumps(
                {
                    "resourceSpans": [
                        {
                            "resource": {
                                "attributes": [{"key": "service.name", "value": {"stringValue": "payment"}}]
                            },
                            "scopeSpans": [
                                {
                                    "spans": [
                                        {
                                            "traceId": trace_id,
                                            "spanId": "1111222233334444",
                                            "name": "PaymentService/Charge",
                                            "startTimeUnixNano": "1765700000000000000",
                                            "endTimeUnixNano": "1765700003000000000",
                                            "status": {"code": "STATUS_CODE_ERROR"},
                                        }
                                    ]
                                }
                            ],
                        }
                    ]
                }
            )
            + "\n",
            encoding="utf-8",
        )
        cfg.live_logs_file.write_text(
            json.dumps(
                {
                    "timestamp": "2026-12-15T00:01:00Z",
                    "service": "payment",
                    "level": "ERROR",
                    "message": "PaymentUnreachable: upstream card gateway timeout 504",
                    "trace_id": trace_id,
                }
            )
            + "\n",
            encoding="utf-8",
        )

        state = run_investigation(
            incident_description="Payment service unreachable with 504 timeouts in checkout",
            incident_id="INC-LIVE-TEST",
            requested_service="payment",
            telemetry_source="live_otel",
            settings=cfg,
        )

        assert state["investigation"]["telemetry_source"] == "live_otel"
        assert len(state["investigation"]["trace_spans"]) == 1
        assert len(state["investigation"]["correlated_traces"]) == 1
        assert state["hypotheses"][0]["root_cause_key"] == "payment_gateway_timeout"
        assert state["safety_gate"]["requires_human_approval"] is True
    finally:
        close_local_qdrant_clients()
