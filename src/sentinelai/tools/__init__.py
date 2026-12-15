"""Telemetry querying tools for logs and metrics."""

from sentinelai.tools.log_query import extract_error_patterns_and_traces, query_logs
from sentinelai.tools.metrics_query import (
    BaseTelemetryProvider,
    LocalSyntheticTelemetryProvider,
    query_metrics,
)

__all__ = [
    "BaseTelemetryProvider",
    "LocalSyntheticTelemetryProvider",
    "extract_error_patterns_and_traces",
    "query_logs",
    "query_metrics",
]
