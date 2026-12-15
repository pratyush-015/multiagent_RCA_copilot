"""Fault injection scenarios for CPU, latency, database, and service failures."""

from __future__ import annotations

import json
import subprocess
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from sentinelai.config import Settings, get_settings
from sentinelai.schemas import FaultInjectionRecord


@dataclass(frozen=True)
class FaultScenarioSpec:
    """Definition of a fault injection scenario against OpenTelemetry Demo."""

    key: str
    title: str
    category: Literal["cpu", "latency", "database", "service_failure", "queue", "memory"]
    target_service: str
    description: str
    flagd_flag: str | None
    flagd_variant: str | None
    docker_action: str | None = None


FAULT_SCENARIOS: dict[str, FaultScenarioSpec] = {
    "cpu_saturation": FaultScenarioSpec(
        key="cpu_saturation",
        title="Ad Service High CPU Saturation (adHighCpu)",
        category="cpu",
        target_service="ad",
        description="Triggers sustained high CPU load inside the OTel Demo Ad service.",
        flagd_flag="adHighCpu",
        flagd_variant="on",
    ),
    "latency_spike": FaultScenarioSpec(
        key="latency_spike",
        title="Shipping & Frontend Latency Spike (5s Delay)",
        category="latency",
        target_service="shipping",
        description="Injects 5-second upstream latency into international shipping and image loading.",
        flagd_flag="intlShippingSlowdown",
        flagd_variant="5sec",
    ),
    "database_failure": FaultScenarioSpec(
        key="database_failure",
        title="Product Catalog / DB Failure",
        category="database",
        target_service="product-catalog",
        description="Triggers failures on database-backed product catalog lookups (and optionally pauses astronomy-db).",
        flagd_flag="productCatalogFailure",
        flagd_variant="on",
    ),
    "payment_service_failure": FaultScenarioSpec(
        key="payment_service_failure",
        title="Payment Service Outage (paymentUnreachable)",
        category="service_failure",
        target_service="payment",
        description="Makes the payment service unreachable from checkout, producing 5xx checkout failures.",
        flagd_flag="paymentUnreachable",
        flagd_variant="on",
    ),
    "cart_service_failure": FaultScenarioSpec(
        key="cart_service_failure",
        title="Cart Service Intermittent Failure (50%)",
        category="service_failure",
        target_service="cart",
        description="Fails 50% of cart service requests backed by Valkey.",
        flagd_flag="cartFailure",
        flagd_variant="50%",
    ),
    "queue_backlog": FaultScenarioSpec(
        key="queue_backlog",
        title="Kafka Consumer Queue Lag (3s Per Message)",
        category="queue",
        target_service="checkout",
        description="Throttles consumer processing by 3000ms per message to build queue backlog.",
        flagd_flag="kafkaQueueProblems",
        flagd_variant="3sec",
    ),
}


def load_fault_events(settings: Settings | None = None) -> list[FaultInjectionRecord]:
    cfg = settings or get_settings()
    if not cfg.fault_events_file.exists():
        return []
    raw = json.loads(cfg.fault_events_file.read_text(encoding="utf-8"))
    return [FaultInjectionRecord(**item) for item in raw]


def _save_fault_events(cfg: Settings, events: list[FaultInjectionRecord]) -> None:
    cfg.ensure_directories()
    cfg.fault_events_file.write_text(
        json.dumps([e.model_dump() for e in events], indent=2),
        encoding="utf-8",
    )


def _update_flagd_variant(cfg: Settings, flag_name: str, variant: str) -> bool:
    if not cfg.flagd_config_path.exists():
        return False
    data = json.loads(cfg.flagd_config_path.read_text(encoding="utf-8"))
    flags = data.get("flags", {})
    if flag_name not in flags:
        return False
    flags[flag_name]["defaultVariant"] = variant
    cfg.flagd_config_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return True


def trigger_fault_scenario(
    scenario_key: str,
    settings: Settings | None = None,
    pause_postgres_on_db_fault: bool = False,
) -> FaultInjectionRecord:
    """Trigger a fault scenario against the OpenTelemetry Demo stack and record the event."""
    if scenario_key not in FAULT_SCENARIOS:
        raise ValueError(f"Unknown fault scenario '{scenario_key}'. Available: {list(FAULT_SCENARIOS)}")

    cfg = settings or get_settings()
    spec = FAULT_SCENARIOS[scenario_key]
    mechanisms: list[str] = []

    if spec.flagd_flag and spec.flagd_variant:
        updated = _update_flagd_variant(cfg, spec.flagd_flag, spec.flagd_variant)
        if updated:
            mechanisms.append(f"flagd:{spec.flagd_flag}={spec.flagd_variant}")
        else:
            mechanisms.append(f"flagd_unavailable:{spec.flagd_flag}={spec.flagd_variant}")

    if scenario_key == "database_failure" and pause_postgres_on_db_fault:
        try:
            proc = subprocess.run(
                ["docker", "pause", "astronomy-db"],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if proc.returncode == 0:
                mechanisms.append("docker_pause:astronomy-db")
        except Exception:
            pass

    record = FaultInjectionRecord(
        fault_id=f"FAULT-{uuid.uuid4().hex[:6].upper()}",
        scenario_key=spec.key,
        category=spec.category,
        target_service=spec.target_service,
        description=spec.description,
        mechanism=", ".join(mechanisms) or "recorded_fault_trigger",
        triggered_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        active=True,
    )

    events = load_fault_events(cfg)
    events.insert(0, record)
    _save_fault_events(cfg, events[:50])
    return record


def clear_all_faults(settings: Settings | None = None) -> int:
    """Reset all known OTel Demo fault flags back to 'off' and unpause DB if paused."""
    cfg = settings or get_settings()
    reset_count = 0
    if cfg.flagd_config_path.exists():
        data = json.loads(cfg.flagd_config_path.read_text(encoding="utf-8"))
        flags = data.get("flags", {})
        for spec in FAULT_SCENARIOS.values():
            if spec.flagd_flag and spec.flagd_flag in flags:
                if flags[spec.flagd_flag].get("defaultVariant") != "off":
                    flags[spec.flagd_flag]["defaultVariant"] = "off"
                    reset_count += 1
        cfg.flagd_config_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    try:
        subprocess.run(
            ["docker", "unpause", "astronomy-db"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        pass

    events = load_fault_events(cfg)
    for ev in events:
        ev.active = False
    if events:
        _save_fault_events(cfg, events)
    return reset_count
