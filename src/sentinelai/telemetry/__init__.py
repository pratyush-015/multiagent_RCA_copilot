"""Live OpenTelemetry & Prometheus ingestion, correlation, timeline, and fault injection."""

from sentinelai.telemetry.correlation import (
    compute_service_performance_from_telemetry,
    correlate_traces_and_logs,
    reconstruct_incident_timeline,
)
from sentinelai.telemetry.fault_injector import (
    FAULT_SCENARIOS,
    clear_all_faults,
    load_fault_events,
    trigger_fault_scenario,
)
from sentinelai.telemetry.log_adapter import (
    OpenSearchLogAdapter,
    OTLPJsonLogAdapter,
    ingest_live_logs,
)
from sentinelai.telemetry.otel_traces import (
    JaegerTraceAdapter,
    OTLPJsonTraceAdapter,
    ingest_live_traces,
)
from sentinelai.telemetry.prometheus_adapter import PrometheusClient

__all__ = [
    "FAULT_SCENARIOS",
    "JaegerTraceAdapter",
    "OTLPJsonLogAdapter",
    "OTLPJsonTraceAdapter",
    "OpenSearchLogAdapter",
    "PrometheusClient",
    "clear_all_faults",
    "compute_service_performance_from_telemetry",
    "correlate_traces_and_logs",
    "ingest_live_logs",
    "ingest_live_traces",
    "load_fault_events",
    "reconstruct_incident_timeline",
    "trigger_fault_scenario",
]
