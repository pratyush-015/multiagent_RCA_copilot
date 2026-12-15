"""Live application log ingestion from OTLP JSONL, OpenSearch, and Docker Compose."""

from __future__ import annotations

import base64
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx

from sentinelai.config import Settings, get_settings
from sentinelai.schemas import LogEntry

_TRACE_ID_RE = re.compile(r"(?:trace_id|traceId|traceID)[=:\"\s]+([0-9a-fA-F]{16,32})")
_SPAN_ID_RE = re.compile(r"(?:span_id|spanId|spanID)[=:\"\s]+([0-9a-fA-F]{8,16})")


def _normalize_level(raw: str | None) -> Literal["INFO", "WARN", "ERROR", "FATAL"]:
    s = (raw or "INFO").upper()
    if "FATAL" in s or "CRIT" in s:
        return "FATAL"
    if "ERR" in s or "FAIL" in s or "EXCEP" in s:
        return "ERROR"
    if "WARN" in s:
        return "WARN"
    return "INFO"


def _ns_to_iso(ts_ns: int | str) -> str:
    try:
        ns = int(ts_ns)
        return datetime.fromtimestamp(ns / 1_000_000_000, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    except Exception:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_hex_id(raw_id: Any) -> str | None:
    if not raw_id:
        return None
    s = str(raw_id)
    if len(s) in (16, 32) and all(c in "0123456789abcdefABCDEF" for c in s):
        return s.lower()
    try:
        return base64.b64decode(s, validate=True).hex()
    except Exception:
        return s


def _extract_error_code(msg: str) -> str | None:
    upper = msg.upper()
    for token in (
        "TIMEOUT",
        "UNAVAILABLE",
        "CONNECTION_REFUSED",
        "OOM",
        "504",
        "500",
        "503",
        "SQL",
        "DEADLOCK",
        "POOL",
    ):
        if token in upper:
            return f"LIVE_{token}"
    return None


class OTLPJsonLogAdapter:
    """Parses OTLP JSON log batches or flat structured JSONL logs."""

    def __init__(self, logs_file: Path) -> None:
        self.logs_file = logs_file

    def parse_lines(
        self,
        service: str | None = None,
        incident_id: str = "LIVE-OTEL",
        limit: int = 100,
    ) -> list[LogEntry]:
        if not self.logs_file.exists():
            return []

        entries: list[LogEntry] = []
        lines = self.logs_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        counter = 1

        for line in reversed(lines[-800:]):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Format A: OTLP ExportLogsServiceRequest JSON
            if "resourceLogs" in payload:
                for res_log in payload.get("resourceLogs", []):
                    res_attrs = {
                        a.get("key"): next(iter(a.get("value", {}).values()), None)
                        for a in res_log.get("resource", {}).get("attributes", [])
                    }
                    svc_name = str(res_attrs.get("service.name", "unknown-service"))
                    if service and svc_name != service:
                        continue

                    for scope_log in res_log.get("scopeLogs", []):
                        for rec in scope_log.get("logRecords", []):
                            body_obj = rec.get("body", {})
                            msg = str(
                                body_obj.get("stringValue")
                                if isinstance(body_obj, dict)
                                else body_obj
                            )
                            lvl = _normalize_level(rec.get("severityText"))
                            ts = _ns_to_iso(rec.get("timeUnixNano") or rec.get("observedTimeUnixNano") or 0)
                            tid = _normalize_hex_id(rec.get("traceId"))
                            sid = _normalize_hex_id(rec.get("spanId"))

                            entries.append(
                                LogEntry(
                                    log_id=f"LIVE-LOG-{counter:03d}",
                                    incident_id=incident_id,
                                    timestamp=ts,
                                    service=svc_name,
                                    level=lvl,
                                    message=msg,
                                    stack_trace=None,
                                    error_code=_extract_error_code(msg) if lvl in ("ERROR", "FATAL", "WARN") else None,
                                    trace_id=tid,
                                    span_id=sid,
                                    telemetry_source="live_otel",
                                )
                            )
                            counter += 1
                            if len(entries) >= limit:
                                return entries
            # Format B: Flat structured JSONL log line
            elif "message" in payload:
                svc_name = str(payload.get("service", "unknown-service"))
                if service and svc_name != service:
                    continue
                msg = str(payload.get("message", ""))
                lvl = _normalize_level(payload.get("level"))
                entries.append(
                    LogEntry(
                        log_id=f"LIVE-LOG-{counter:03d}",
                        incident_id=incident_id,
                        timestamp=str(
                            payload.get("timestamp")
                            or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                        ),
                        service=svc_name,
                        level=lvl,
                        message=msg,
                        stack_trace=payload.get("stack_trace"),
                        error_code=payload.get("error_code") or (_extract_error_code(msg) if lvl in ("ERROR", "FATAL", "WARN") else None),
                        trace_id=payload.get("trace_id"),
                        span_id=payload.get("span_id"),
                        telemetry_source="live_otel",
                    )
                )
                counter += 1
                if len(entries) >= limit:
                    return entries
        return entries


class OpenSearchLogAdapter:
    """Queries logs from OpenTelemetry Demo OpenSearch index (`otel-logs*`)."""

    def __init__(self, base_url: str = "http://localhost:9200", timeout: float = 4.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def fetch_logs(
        self,
        service: str | None = None,
        incident_id: str = "LIVE-OTEL",
        limit: int = 80,
    ) -> list[LogEntry]:
        query: dict[str, Any] = {
            "size": limit,
            "sort": [{"@timestamp": {"order": "desc"}}],
        }
        if service:
            query["query"] = {"match": {"resource.attributes.service.name": service}}

        try:
            resp = httpx.post(
                f"{self.base_url}/otel-logs*/_search",
                json=query,
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                return []
            hits = resp.json().get("hits", {}).get("hits", [])
        except Exception:
            return []

        entries: list[LogEntry] = []
        for idx, hit in enumerate(hits, start=1):
            src = hit.get("_source", {})
            res_attrs = src.get("resource", {}).get("attributes", {})
            svc_name = str(res_attrs.get("service.name", service or "unknown-service"))
            msg = str(src.get("body", ""))
            lvl = _normalize_level(src.get("severityText"))
            entries.append(
                LogEntry(
                    log_id=f"LIVE-LOG-{idx:03d}",
                    incident_id=incident_id,
                    timestamp=str(src.get("@timestamp", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))),
                    service=svc_name,
                    level=lvl,
                    message=msg,
                    error_code=_extract_error_code(msg) if lvl in ("ERROR", "FATAL", "WARN") else None,
                    trace_id=src.get("traceId"),
                    span_id=src.get("spanId"),
                    telemetry_source="live_otel",
                )
            )
        return entries


def fetch_docker_compose_logs(
    settings: Settings,
    service: str | None = None,
    incident_id: str = "LIVE-OTEL",
    tail: int = 80,
) -> list[LogEntry]:
    """Fallback adapter reading container stdout logs from the OTel Demo compose stack."""
    compose_base = settings.otel_demo_dir / "compose.yaml"
    if not compose_base.exists():
        return []

    cmd = [
        "docker",
        "compose",
        "--env-file",
        str(settings.otel_demo_dir / ".env"),
        "-f",
        str(compose_base),
        "-f",
        str(settings.otel_demo_dir / "compose.observability.yaml"),
        "-f",
        str(settings.project_root / "infra" / "compose.sentinel.yaml"),
        "logs",
        "--no-color",
        "--timestamps",
        f"--tail={tail}",
    ]
    if service:
        cmd.append(service)

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if proc.returncode != 0:
            return []
    except Exception:
        return []

    entries: list[LogEntry] = []
    for idx, line in enumerate(proc.stdout.splitlines(), start=1):
        if "|" not in line:
            continue
        svc_part, rest = line.split("|", 1)
        svc_name = svc_part.strip()
        rest = rest.strip()
        tokens = rest.split(" ", 1)
        ts = tokens[0] if len(tokens) == 2 and "T" in tokens[0] else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        msg = tokens[1] if len(tokens) == 2 and "T" in tokens[0] else rest
        lvl = _normalize_level(msg)
        tid_m = _TRACE_ID_RE.search(msg)
        sid_m = _SPAN_ID_RE.search(msg)
        entries.append(
            LogEntry(
                log_id=f"LIVE-LOG-{idx:03d}",
                incident_id=incident_id,
                timestamp=ts,
                service=svc_name,
                level=lvl,
                message=msg[:600],
                error_code=_extract_error_code(msg) if lvl in ("ERROR", "FATAL", "WARN") else None,
                trace_id=tid_m.group(1).lower() if tid_m else None,
                span_id=sid_m.group(1).lower() if sid_m else None,
                telemetry_source="live_otel",
            )
        )
    return entries


def ingest_live_logs(
    settings: Settings | None = None,
    service: str | None = None,
    incident_id: str = "LIVE-OTEL",
    limit: int = 80,
) -> list[LogEntry]:
    """Ingest live logs from OTLP JSONL export, OpenSearch, or Docker Compose stdout."""
    cfg = settings or get_settings()

    logs = OTLPJsonLogAdapter(cfg.live_logs_file).parse_lines(
        service=service, incident_id=incident_id, limit=limit
    )
    if not logs:
        logs = OpenSearchLogAdapter(cfg.opensearch_url).fetch_logs(
            service=service, incident_id=incident_id, limit=limit
        )
    if not logs:
        logs = fetch_docker_compose_logs(cfg, service=service, incident_id=incident_id, tail=limit)

    priority = {"FATAL": 0, "ERROR": 1, "WARN": 2, "INFO": 3}
    logs.sort(key=lambda l: (priority.get(l.level, 9), l.timestamp))
    return logs[:limit]
