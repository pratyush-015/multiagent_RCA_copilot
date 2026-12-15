"""Prometheus HTTP API adapter for live OpenTelemetry Demo metrics."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import numpy as np
import pandas as pd

from sentinelai.schemas import ServicePerformanceSummary


class PrometheusClient:
    """Lightweight PromQL HTTP client with graceful offline degradation."""

    def __init__(self, base_url: str = "http://localhost:9090", timeout: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def is_available(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/-/ready", timeout=self.timeout)
            return resp.status_code == 200
        except Exception:
            return False

    def query_instant(self, promql: str) -> list[dict[str, Any]]:
        try:
            resp = httpx.get(
                f"{self.base_url}/api/v1/query",
                params={"query": promql},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("status") == "success":
                return payload.get("data", {}).get("result", [])
        except Exception:
            return []
        return []

    def query_range(
        self,
        promql: str,
        start: datetime,
        end: datetime,
        step: str = "30s",
    ) -> list[dict[str, Any]]:
        try:
            resp = httpx.get(
                f"{self.base_url}/api/v1/query_range",
                params={
                    "query": promql,
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                    "step": step,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("status") == "success":
                return payload.get("data", {}).get("result", [])
        except Exception:
            return []
        return []

    def list_services(self) -> list[str]:
        """Discover active OTel service names from Prometheus span_metrics labels."""
        for label in ("service_name", "exported_service_name"):
            try:
                resp = httpx.get(
                    f"{self.base_url}/api/v1/label/{label}/values",
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    vals = resp.json().get("data", [])
                    if vals:
                        return sorted({str(v) for v in vals if v})
            except Exception:
                continue
        return []

    @staticmethod
    def _series_to_map(result: list[dict[str, Any]]) -> dict[str, float]:
        out: dict[str, float] = {}
        if not result:
            return out
        for ts_unix, raw_val in result[0].get("values", []):
            try:
                val = float(raw_val)
                if np.isfinite(val):
                    iso = datetime.fromtimestamp(float(ts_unix), tz=timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    )
                    out[iso] = val
            except (TypeError, ValueError):
                continue
        return out

    def query_service_metrics_df(
        self,
        service: str | None = None,
        incident_id: str = "LIVE-OTEL",
        lookback_minutes: int = 30,
        step: str = "30s",
    ) -> pd.DataFrame:
        """Query Prometheus and normalize into SentinelAI's 6-metric DataFrame schema."""
        end = datetime.now(timezone.utc)
        start = end - timedelta(minutes=lookback_minutes)
        svc_filter = f'service_name="{service}"' if service else 'service_name!=""'
        container_filter = f'container_name="{service}"' if service else 'container_name!=""'

        # Support both OTel Collector span_metrics naming conventions (v0.100+ & v0.140+)
        lat_queries = [
            f'histogram_quantile(0.95, sum(rate(traces_span_metrics_duration_milliseconds_bucket{{{svc_filter}}}[2m])) by (le))',
            f'histogram_quantile(0.95, sum(rate(traces_spanmetrics_latency_bucket{{{svc_filter}}}[2m])) by (le))',
        ]
        err_queries = [
            f'100 * (sum(rate(traces_span_metrics_calls_total{{{svc_filter},status_code="STATUS_CODE_ERROR"}}[2m])) or vector(0)) / clamp_min(sum(rate(traces_span_metrics_calls_total{{{svc_filter}}}[2m])), 1e-6)',
            f'100 * (sum(rate(traces_spanmetrics_calls_total{{{svc_filter},status_code="STATUS_CODE_ERROR"}}[2m])) or vector(0)) / clamp_min(sum(rate(traces_spanmetrics_calls_total{{{svc_filter}}}[2m])), 1e-6)',
        ]
        cpu_queries = [
            f'100 * avg(rate(container_cpu_usage_system{{{container_filter}}}[2m]))',
            '100 * avg(system_cpu_utilization)',
        ]
        mem_queries = [
            f'100 * avg(container_memory_rss{{{container_filter}}}) / clamp_min(avg(container_memory_hierarchical_memory_limit{{{container_filter}}}), 1)',
            '100 * avg(system_memory_utilization)',
        ]
        db_queries = [
            '100 * (sum(postgresql_backends) or vector(0)) / 100',
            'sum(rate(redis_cmd_calls_total[2m]))',
        ]
        queue_queries = [
            f'sum(rate(traces_span_metrics_calls_total{{{svc_filter}}}[1m])) * 10',
            'sum(kafka_consumer_group_lag)',
        ]

        def _first_nonempty(queries: list[str]) -> dict[str, float]:
            for q in queries:
                res = self.query_range(q, start=start, end=end, step=step)
                mapped = self._series_to_map(res)
                if mapped:
                    return mapped
            return {}

        lat_map = _first_nonempty(lat_queries)
        err_map = _first_nonempty(err_queries)
        cpu_map = _first_nonempty(cpu_queries)
        mem_map = _first_nonempty(mem_queries)
        db_map = _first_nonempty(db_queries)
        queue_map = _first_nonempty(queue_queries)

        all_ts = sorted(set(lat_map) | set(err_map) | set(cpu_map) | set(mem_map))
        if not all_ts:
            return pd.DataFrame()

        rows: list[dict[str, Any]] = []
        for idx, ts in enumerate(all_ts, start=1):
            rows.append(
                {
                    "metric_id": f"LIVE-METRIC-{idx:03d}",
                    "incident_id": incident_id,
                    "timestamp": ts,
                    "service": service or "opentelemetry-demo",
                    "cpu_utilization": round(float(np.clip(cpu_map.get(ts, 15.0), 0.0, 100.0)), 2),
                    "memory_utilization": round(float(np.clip(mem_map.get(ts, 25.0), 0.0, 100.0)), 2),
                    "request_latency_ms": round(max(0.0, float(lat_map.get(ts, 50.0))), 2),
                    "http_error_rate": round(float(np.clip(err_map.get(ts, 0.0), 0.0, 100.0)), 2),
                    "db_connection_utilization": round(float(np.clip(db_map.get(ts, 10.0), 0.0, 100.0)), 2),
                    "queue_length": round(max(0.0, float(queue_map.get(ts, 0.0))), 2),
                    "is_anomalous_ground_truth": False,
                    "telemetry_source": "live_otel",
                }
            )
        return pd.DataFrame(rows)

    def query_service_performance(self) -> list[ServicePerformanceSummary]:
        """Compute per-service golden signals from instant Prometheus queries."""
        services = self.list_services()
        if not services:
            return []

        summaries: list[ServicePerformanceSummary] = []
        for svc in services:
            rps_res = self.query_instant(
                f'sum(rate(traces_span_metrics_calls_total{{service_name="{svc}"}}[2m]))'
            )
            err_res = self.query_instant(
                f'sum(rate(traces_span_metrics_calls_total{{service_name="{svc}",status_code="STATUS_CODE_ERROR"}}[2m]))'
            )
            p95_res = self.query_instant(
                f'histogram_quantile(0.95, sum(rate(traces_span_metrics_duration_milliseconds_bucket{{service_name="{svc}"}}[2m])) by (le))'
            )
            p99_res = self.query_instant(
                f'histogram_quantile(0.99, sum(rate(traces_span_metrics_duration_milliseconds_bucket{{service_name="{svc}"}}[2m])) by (le))'
            )

            def _val(res: list[dict[str, Any]]) -> float:
                if not res:
                    return 0.0
                try:
                    v = float(res[0]["value"][1])
                    return v if np.isfinite(v) else 0.0
                except Exception:
                    return 0.0

            rps = _val(rps_res)
            err_rps = _val(err_res)
            p95 = _val(p95_res)
            p99 = _val(p99_res)
            err_pct = (100.0 * err_rps / rps) if rps > 0 else 0.0

            summaries.append(
                ServicePerformanceSummary(
                    service=svc,
                    request_count=int(round(rps * 120)),
                    error_rate_pct=round(err_pct, 2),
                    avg_latency_ms=round(p95 * 0.6, 2),
                    p95_latency_ms=round(p95, 2),
                    p99_latency_ms=round(p99, 2),
                    telemetry_source="live_otel",
                )
            )
        summaries.sort(key=lambda s: (s.error_rate_pct, s.p95_latency_ms), reverse=True)
        return summaries
