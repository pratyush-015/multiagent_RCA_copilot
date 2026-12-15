"""Manage the OpenTelemetry Demo Docker Compose stack and fault scenarios."""

from __future__ import annotations

import argparse
import subprocess
import sys

from sentinelai.config import get_settings
from sentinelai.telemetry.fault_injector import (
    FAULT_SCENARIOS,
    clear_all_faults,
    trigger_fault_scenario,
)
from sentinelai.telemetry.otel_traces import JaegerTraceAdapter
from sentinelai.telemetry.prometheus_adapter import PrometheusClient


def _compose_base_cmd() -> list[str]:
    cfg = get_settings()
    return [
        "docker",
        "compose",
        "--env-file",
        str(cfg.otel_demo_dir / ".env"),
        "-f",
        str(cfg.otel_demo_dir / "compose.yaml"),
        "-f",
        str(cfg.otel_demo_dir / "compose.observability.yaml"),
        "-f",
        str(cfg.project_root / "infra" / "compose.sentinel.yaml"),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="SentinelAI OpenTelemetry Demo manager")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("up", help="Start OpenTelemetry Demo + observability stack")
    sub.add_parser("down", help="Stop OpenTelemetry Demo stack")
    sub.add_parser("status", help="Check Prometheus, Jaeger, and container status")
    fault_p = sub.add_parser("fault", help="Trigger a fault injection scenario")
    fault_p.add_argument("scenario", choices=list(FAULT_SCENARIOS))
    sub.add_parser("clear-faults", help="Reset all injected faults")

    args = parser.parse_args()
    cfg = get_settings()

    if args.cmd == "up":
        cmd = _compose_base_cmd() + ["up", "-d"]
        return subprocess.call(cmd)
    if args.cmd == "down":
        cmd = _compose_base_cmd() + ["down"]
        return subprocess.call(cmd)
    if args.cmd == "status":
        prom = PrometheusClient(cfg.prometheus_url)
        jaeger = JaegerTraceAdapter(cfg.jaeger_url)
        print(f"Prometheus ({cfg.prometheus_url}): {'UP' if prom.is_available() else 'DOWN'}")
        print(f"Jaeger     ({cfg.jaeger_url}): {'UP' if jaeger.is_available() else 'DOWN'}")
        print(f"OTel Traces file: {cfg.live_traces_file.exists()} ({cfg.live_traces_file})")
        print(f"OTel Logs file  : {cfg.live_logs_file.exists()} ({cfg.live_logs_file})")
        return 0
    if args.cmd == "fault":
        rec = trigger_fault_scenario(args.scenario, settings=cfg)
        print(f"Triggered {rec.fault_id}: {rec.scenario_key} on {rec.target_service} ({rec.mechanism})")
        return 0
    if args.cmd == "clear-faults":
        cnt = clear_all_faults(settings=cfg)
        print(f"Reset {cnt} flagd fault(s) and cleared active fault flags.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
