"""Log querying and pattern extraction tools for synthetic and live OTel logs."""

from __future__ import annotations

from collections import Counter

from sentinelai.config import Settings, get_settings
from sentinelai.data.generators import load_demo_datasets
from sentinelai.schemas import LogEntry, TelemetrySource
from sentinelai.telemetry.log_adapter import ingest_live_logs


def query_logs(
    incident_id: str | None = None,
    service: str | None = None,
    levels: tuple[str, ...] = ("FATAL", "ERROR", "WARN", "INFO"),
    keyword: str | None = None,
    limit: int = 50,
    settings: Settings | None = None,
    telemetry_source: TelemetrySource | str | None = None,
) -> list[LogEntry]:
    """Query synthetic or live OpenTelemetry application logs with optional filters."""
    cfg = settings or get_settings()
    source = telemetry_source or cfg.telemetry_source

    if source == "live_otel":
        logs = ingest_live_logs(
            settings=cfg,
            service=service,
            incident_id=incident_id or "LIVE-OTEL",
            limit=max(limit, 80),
        )
    else:
        _, logs, _ = load_demo_datasets(settings=cfg, auto_seed=True)

    filtered: list[LogEntry] = []
    kw = keyword.lower().strip() if keyword else None
    level_set = {lvl.upper() for lvl in levels}

    for entry in logs:
        if source != "live_otel" and incident_id and entry.incident_id != incident_id:
            continue
        if service and entry.service != service:
            continue
        if entry.level.upper() not in level_set:
            continue
        if kw:
            haystack = f"{entry.message} {entry.error_code or ''} {entry.stack_trace or ''}".lower()
            if kw not in haystack:
                continue
        filtered.append(entry)

    priority = {"FATAL": 0, "ERROR": 1, "WARN": 2, "INFO": 3}
    filtered.sort(key=lambda e: (priority.get(e.level, 9), e.timestamp))
    return filtered[:limit]


def extract_error_patterns_and_traces(
    logs: list[LogEntry],
) -> tuple[list[str], list[str], list[str]]:
    """Extract distinct error codes/patterns, stack traces, and LOG-xxx citations."""
    if not logs:
        return [], [], []

    code_counts: Counter[str] = Counter()
    patterns: list[str] = []
    traces: list[str] = []
    ref_ids: list[str] = []

    for entry in logs:
        if entry.level in ("FATAL", "ERROR", "WARN"):
            ref_ids.append(entry.log_id)
        if entry.error_code:
            code_counts[entry.error_code] += 1
        if entry.level in ("FATAL", "ERROR"):
            patterns.append(f"[{entry.log_id}] {entry.level}: {entry.message}")
        if entry.stack_trace and entry.stack_trace not in traces:
            traces.append(entry.stack_trace)

    summary_patterns = [f"{code} (occurrences={cnt})" for code, cnt in code_counts.most_common()]
    summary_patterns.extend(patterns[:5])
    return summary_patterns, traces, ref_ids
