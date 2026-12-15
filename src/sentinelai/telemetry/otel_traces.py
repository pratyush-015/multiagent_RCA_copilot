"""OpenTelemetry trace ingestion from Jaeger HTTP API and OTLP JSONL exports."""

from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from sentinelai.config import Settings, get_settings
from sentinelai.schemas import TraceSpan


def _ns_to_iso(ts_ns: int | str) -> str:
    try:
        ns = int(ts_ns)
        return datetime.fromtimestamp(ns / 1_000_000_000, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    except Exception:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _us_to_iso(ts_us: int | float) -> str:
    try:
        return datetime.fromtimestamp(float(ts_us) / 1_000_000, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    except Exception:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _otlp_attrs_to_dict(attrs: list[dict[str, Any]] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in attrs or []:
        key = item.get("key")
        val_obj = item.get("value", {})
        if not key or not isinstance(val_obj, dict):
            continue
        for vtype in ("stringValue", "intValue", "doubleValue", "boolValue"):
            if vtype in val_obj:
                out[str(key)] = val_obj[vtype]
                break
    return out


def _normalize_hex_id(raw_id: Any) -> str:
    if raw_id is None:
        return ""
    s = str(raw_id)
    # OTel collector JSON exporter may encode traceId/spanId as hex or base64
    if len(s) in (16, 32) and all(c in "0123456789abcdefABCDEF" for c in s):
        return s.lower()
    try:
        decoded = base64.b64decode(s, validate=True)
        return decoded.hex()
    except Exception:
        return s


class JaegerTraceAdapter:
    """Queries traces from Jaeger Query HTTP API (/api/services, /api/traces)."""

    def __init__(self, base_url: str = "http://localhost:16686", timeout: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def is_available(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/api/services", timeout=self.timeout)
            return resp.status_code == 200
        except Exception:
            return False

    def list_services(self) -> list[str]:
        try:
            resp = httpx.get(f"{self.base_url}/api/services", timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json().get("data", []) or []
            return sorted(str(s) for s in data if s and s != "jaeger-all-in-one")
        except Exception:
            return []

    def fetch_traces(
        self,
        service: str | None = None,
        lookback: str = "1h",
        limit: int = 25,
    ) -> list[TraceSpan]:
        services = [service] if service else self.list_services()[:5]
        spans: list[TraceSpan] = []

        for svc in services:
            if not svc:
                continue
            try:
                resp = httpx.get(
                    f"{self.base_url}/api/traces",
                    params={"service": svc, "lookback": lookback, "limit": limit},
                    timeout=self.timeout,
                )
                if resp.status_code != 200:
                    continue
                traces = resp.json().get("data", []) or []
                for trace in traces:
                    processes = trace.get("processes", {})
                    for raw_span in trace.get("spans", []):
                        proc = processes.get(raw_span.get("processID", ""), {})
                        svc_name = proc.get("serviceName", svc)
                        tags = {t["key"]: t.get("value") for t in raw_span.get("tags", []) if "key" in t}
                        has_error = bool(
                            tags.get("error") is True
                            or str(tags.get("otel.status_code", "")).upper() == "ERROR"
                            or int(tags.get("http.status_code", 200) or 200) >= 500
                        )
                        parent_id = None
                        for ref in raw_span.get("references", []):
                            if ref.get("refType") == "CHILD_OF":
                                parent_id = ref.get("spanID")
                                break

                        spans.append(
                            TraceSpan(
                                trace_id=str(raw_span.get("traceID", trace.get("traceID", ""))),
                                span_id=str(raw_span.get("spanID", "")),
                                parent_span_id=parent_id,
                                service=str(svc_name),
                                operation=str(raw_span.get("operationName", "unknown")),
                                start_time=_us_to_iso(raw_span.get("startTime", 0)),
                                duration_ms=round(float(raw_span.get("duration", 0)) / 1000.0, 3),
                                status_code="ERROR" if has_error else "OK",
                                error=has_error,
                                attributes=tags,
                                telemetry_source="live_otel",
                            )
                        )
            except Exception:
                continue
        return spans


class OTLPJsonTraceAdapter:
    """Reads OTLP JSON trace lines exported by the OpenTelemetry Collector file exporter."""

    def __init__(self, traces_file: Path) -> None:
        self.traces_file = traces_file

    def parse_lines(self, service: str | None = None, limit: int = 200) -> list[TraceSpan]:
        if not self.traces_file.exists():
            return []

        spans: list[TraceSpan] = []
        lines = self.traces_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line in reversed(lines[-500:]):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue

            for res_span in payload.get("resourceSpans", []):
                res_attrs = _otlp_attrs_to_dict(res_span.get("resource", {}).get("attributes"))
                svc_name = str(res_attrs.get("service.name", "unknown-service"))
                if service and svc_name != service:
                    continue

                for scope_span in res_span.get("scopeSpans", []):
                    for sp in scope_span.get("spans", []):
                        start_ns = int(sp.get("startTimeUnixNano", 0) or 0)
                        end_ns = int(sp.get("endTimeUnixNano", start_ns) or start_ns)
                        dur_ms = max(0.0, (end_ns - start_ns) / 1_000_000.0)
                        status_obj = sp.get("status", {})
                        status_code_raw = str(status_obj.get("code", "STATUS_CODE_UNSET"))
                        is_err = "ERROR" in status_code_raw.upper()
                        attrs = _otlp_attrs_to_dict(sp.get("attributes"))

                        spans.append(
                            TraceSpan(
                                trace_id=_normalize_hex_id(sp.get("traceId")),
                                span_id=_normalize_hex_id(sp.get("spanId")),
                                parent_span_id=_normalize_hex_id(sp.get("parentSpanId")) or None,
                                service=svc_name,
                                operation=str(sp.get("name", "unknown")),
                                start_time=_ns_to_iso(start_ns),
                                duration_ms=round(dur_ms, 3),
                                status_code="ERROR" if is_err else "OK",
                                error=is_err,
                                attributes=attrs,
                                telemetry_source="live_otel",
                            )
                        )
                        if len(spans) >= limit:
                            return spans
        return spans


def ingest_live_traces(
    settings: Settings | None = None,
    service: str | None = None,
    limit: int = 100,
) -> list[TraceSpan]:
    """Ingest live OpenTelemetry traces from OTLP file export and/or Jaeger HTTP API."""
    cfg = settings or get_settings()
    collected: dict[tuple[str, str], TraceSpan] = {}

    file_adapter = OTLPJsonTraceAdapter(cfg.live_traces_file)
    for sp in file_adapter.parse_lines(service=service, limit=limit):
        collected[(sp.trace_id, sp.span_id)] = sp

    if len(collected) < limit:
        jaeger = JaegerTraceAdapter(base_url=cfg.jaeger_url)
        for sp in jaeger.fetch_traces(service=service, limit=max(10, limit // 4)):
            collected.setdefault((sp.trace_id, sp.span_id), sp)

    result = list(collected.values())
    result.sort(key=lambda s: (not s.error, s.start_time), reverse=False)
    return result[:limit]
