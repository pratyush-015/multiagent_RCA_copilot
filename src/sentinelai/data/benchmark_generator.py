"""Day 4: Reproducible 54-incident held-out benchmark generator.

Strictly separated from ML training data (`data/demo/`) and indexed RAG knowledge
(`data/knowledge/`). Combines:
- 36 controlled synthetic incidents (3 difficulty tiers x 12 root causes)
- 18 public-postmortem-inspired incidents (original summaries of publicly documented
  outage patterns; no proprietary logs or verbatim copyrighted text copied)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sentinelai.config import Settings, get_settings
from sentinelai.schemas import ROOT_CAUSE_CATALOG, Severity


@dataclass(frozen=True)
class BenchmarkTemplate:
    """Template for a single held-out benchmark incident."""

    incident_id: str
    title: str
    description: str
    service: str
    severity: Severity
    root_cause_key: str
    origin: str  # "synthetic_controlled" | "public_postmortem_inspired"
    difficulty: str  # "standard" | "noisy" | "hard"
    expected_doc_ids: tuple[str, ...]
    cpu_delta: float
    mem_delta: float
    latency_delta: float
    error_delta: float
    db_conn_delta: float
    queue_delta: float
    include_logs: bool
    log_level: str
    log_message: str
    reference_pattern: str


# Mapping reusable pre-existing docs (runbooks / tech docs) per root cause.
# Held-out benchmark incidents NEVER index their own answers.
REUSABLE_DOCS: dict[str, tuple[str, ...]] = {
    "db_connection_pool_exhaustion": ("RUNBOOK-DB-001", "TECHDOC-DB-001"),
    "cpu_saturation": ("RUNBOOK-CPU-002",),
    "memory_leak": ("RUNBOOK-MEM-003",),
    "cache_miss_storm": ("RUNBOOK-CACHE-004", "TECHDOC-CACHE-003"),
    "payment_gateway_timeout": ("RUNBOOK-PAY-005", "TECHDOC-PAY-002"),
    "queue_backlog": ("RUNBOOK-QUEUE-006",),
    "slow_database_queries": ("RUNBOOK-SQL-007",),
    "faulty_deployment": ("RUNBOOK-DEP-008",),
    "dns_resolution_failure": ("RUNBOOK-DNS-009",),
    "disk_pressure": ("RUNBOOK-DISK-010",),
    "network_packet_loss": ("RUNBOOK-NET-011",),
    "auth_service_failure": ("RUNBOOK-AUTH-012",),
}

# 12 root causes x 3 controlled synthetic tiers = 36 incidents
_CONTROLLED_SPECS: list[tuple[str, str, str, str, str, str, tuple[float, float, float, float, float, float], bool, str]] = [
    # (rc_key, service, std_desc, noisy_desc, hard_desc, log_std, deltas(cpu,mem,lat,err,db,q), hard_has_logs, hard_log)
    (
        "db_connection_pool_exhaustion",
        "billing-service",
        "Billing API threads stuck waiting for PostgreSQL connections; active pool maxed out at 100/100.",
        "Elevated response times and intermittent 5xx errors while DB sessions pile up during invoicing batch.",
        "Customer invoicing stalled with sporadic timeouts; downstream calls appear sluggish.",
        "Unable to borrow JDBC connection from pool before 3s deadline",
        (14.0, 9.0, 1280.0, 13.5, 65.0, 22.0),
        False,
        "",
    ),
    (
        "cpu_saturation",
        "pricing-service",
        "Pricing engine containers hit CPU quota throttling with elevated run-queue latency.",
        "Latency climbed sharply during discount recalculation; host compute cores nearly pinned.",
        "Dynamic pricing requests timing out intermittently under burst traffic.",
        "Linux CFS bandwidth throttling active on worker pods",
        (64.0, 7.0, 760.0, 5.2, 5.0, 32.0),
        True,
        "Worker executor queue saturated; slow computation cycle",
    ),
    (
        "memory_leak",
        "session-service",
        "Session pods experienced gradual heap exhaustion followed by container OOMKilled restarts.",
        "Service latency fluctuates alongside frequent full garbage collection pauses and rising RSS.",
        "Pods restarting every few hours without recent code deployments.",
        "Container exited with code 137 after heap allocation failure",
        (16.0, 60.0, 580.0, 8.8, 4.0, 10.0),
        False,
        "",
    ),
    (
        "cache_miss_storm",
        "storefront-service",
        "In-memory Redis cluster eviction caused a cache miss storm and massive origin read amplification.",
        "Sudden spike in database read traffic and API p95 after cluster key expiry window.",
        "Product pages slow across all regions immediately after scheduled maintenance flush.",
        "Keyspace hit ratio dropped below 18%; fallback reads throttled",
        (26.0, 11.0, 890.0, 6.9, 44.0, 19.0),
        True,
        "Origin fallback concurrency surged following cache misses",
    ),
    (
        "payment_gateway_timeout",
        "billing-service",
        "Upstream external card processor stopped responding within 5s, opening payment circuit breakers.",
        "Checkout confirmations returning 504 errors while internal compute and database stay nominal.",
        "Intermittent settlement failures reported by merchants for credit card orders.",
        "HTTP 504 ReadTimeout contacting external PSP authorization endpoint",
        (5.0, 4.0, 2020.0, 21.0, 6.0, 18.0),
        True,
        "External gateway latency spiked above SLA threshold",
    ),
    (
        "queue_backlog",
        "notification-service",
        "Asynchronous event queue consumer lag climbed past 40k messages with frequent group rebalances.",
        "Order confirmation emails severely delayed; broker partition offset lag expanding continuously.",
        "Downstream notifications delayed by 20 minutes despite healthy HTTP ingress.",
        "Consumer poll interval exceeded limit; partition rebalance loop",
        (13.0, 11.0, 510.0, 3.8, 7.0, 780.0),
        False,
        "",
    ),
    (
        "slow_database_queries",
        "analytics-service",
        "Unindexed full sequential scan on audit_events saturated DB I/O and triggered statement timeouts.",
        "Reporting queries taking over 4 seconds while replica read latency and active sessions rise.",
        "Dashboard queries intermittently canceled with elevated response latency.",
        "PostgreSQL statement timeout canceled sequential table scan",
        (21.0, 8.0, 1210.0, 6.2, 36.0, 20.0),
        True,
        "Query planner chose sequential scan over 30M rows",
    ),
    (
        "faulty_deployment",
        "checkout-service",
        "HTTP 500 error spike began two minutes after rollout of canary release v3.4.1.",
        "Unhandled null attribute exceptions surged right after automated CI/CD deployment sync.",
        "Error rate jumped abruptly from 0.4% to 29% with flat CPU and normal DB usage.",
        "Canary release v3.4.1 failed health check with unhandled exception",
        (7.0, 5.0, 290.0, 28.0, 4.0, 9.0),
        True,
        "Regression detected in latest rollout revision",
    ),
    (
        "dns_resolution_failure",
        "edge-proxy",
        "Service discovery lookups returned intermittent NXDOMAIN and SERVFAIL from cluster DNS.",
        "Upstream proxy requests failing to resolve internal hostnames during traffic ramp.",
        "Cross-service calls intermittently fail to connect before TCP handshake.",
        "Temporary failure in name resolution on internal cluster domain",
        (6.0, 3.0, 1080.0, 18.5, 2.0, 14.0),
        False,
        "",
    ),
    (
        "disk_pressure",
        "log-pipeline",
        "Unrotated debug logs consumed 98% of /var/log volume causing ENOSPC write failures.",
        "Node disk pressure taint evicted ingestion pods as WAL fsync latency spiked.",
        "Telemetry writes failing intermittently on two stateful ingestion nodes.",
        "No space left on device while flushing WAL buffer segment",
        (14.0, 12.0, 670.0, 10.8, 4.0, 280.0),
        True,
        "Volume usage crossed 97% critical watermark",
    ),
    (
        "network_packet_loss",
        "inventory-service",
        "Inter-zone peering link experienced 4% packet loss causing TCP retransmissions and gRPC drops.",
        "Cross-AZ RPC calls show extreme jitter and socket resets while host resources stay idle.",
        "Intermittent RPC UNAVAILABLE errors affecting only cross-zone traffic.",
        "TCP retransmission spike and gRPC UNAVAILABLE across AZ link",
        (8.0, 4.0, 1010.0, 12.1, 13.0, 42.0),
        True,
        "Network probe recorded elevated packet loss between zones",
    ),
    (
        "auth_service_failure",
        "identity-service",
        "Bearer token verification rejected valid sessions after incomplete JWKS signing key rotation.",
        "Surge in HTTP 401 and 503 auth errors affecting login and protected checkout endpoints.",
        "Users unexpectedly logged out across web and mobile apps with valid credentials.",
        "Unknown signing key id in JWKS verifier cache",
        (15.0, 6.0, 390.0, 26.0, 10.0, 12.0),
        False,
        "",
    ),
]

# 18 original paraphrased incidents inspired by publicly documented SRE postmortem patterns
_PUBLIC_INSPIRED_SPECS: list[tuple[str, str, str, str, Severity, str, tuple[float, float, float, float, float, float], str, str]] = [
    ("BENCH-PUB-001", "WAF-Style Regex CPU Exhaustion", "edge-proxy", "cpu_saturation", "CRITICAL", "A newly pushed regular expression caused catastrophic backtracking and pinned proxy CPU cores at 99%.", (68.0, 6.0, 910.0, 12.0, 3.0, 40.0), "Catastrophic regex CPU spike pinned edge workers", "Public pattern: edge regex backtracking outage (paraphrased)"),
    ("BENCH-PUB-002", "Primary DB Pool Saturation During Replay", "order-service", "db_connection_pool_exhaustion", "CRITICAL", "Traffic replay exhausted database connection pools while active checkout transactions stalled on lock waits.", (15.0, 9.0, 1420.0, 16.0, 69.0, 28.0), "Connection pool exhausted under burst replay", "Public pattern: DB connection saturation postmortem (paraphrased)"),
    ("BENCH-PUB-003", "Retail Peak Checkout Lock & Pool Drain", "checkout-service", "db_connection_pool_exhaustion", "HIGH", "External API latency inside a DB transaction held JDBC connections open until the checkout pool drained.", (12.0, 7.0, 1360.0, 14.0, 66.0, 24.0), "Held JDBC connections timed out waiting for pool", "Public pattern: transaction-scoped HTTP call pool drain"),
    ("BENCH-PUB-004", "Hot-Key Redis Cluster Stampede", "catalog-service", "cache_miss_storm", "HIGH", "Synchronized expiry of hot product keys caused a cache miss storm and 10x origin database read load.", (28.0, 10.0, 950.0, 8.2, 48.0, 21.0), "Redis hot-key expiration triggered origin stampede", "Public pattern: thundering-herd cache eviction incident"),
    ("BENCH-PUB-005", "CDN Cold-Cache Origin Overload", "media-service", "cache_miss_storm", "HIGH", "Edge cache purge invalidated regional object keys simultaneously, spiking origin latency and DB lookups.", (24.0, 8.0, 870.0, 6.0, 41.0, 18.0), "Edge cache purge flooded origin cluster", "Public pattern: CDN cold cache miss storm"),
    ("BENCH-PUB-006", "Regional PSP Timeout Cascade", "payment-service", "payment_gateway_timeout", "CRITICAL", "External payment gateway suffered regional degradation, returning 504 timeouts after 5000ms.", (5.0, 4.0, 2180.0, 23.0, 7.0, 20.0), "External card processor regional 504 timeout", "Public pattern: third-party payment outage cascade"),
    ("BENCH-PUB-007", "3DS Verification ReadTimeout Surge", "payment-service", "payment_gateway_timeout", "HIGH", "Slow upstream 3DS verification exhausted outbound HTTP pools and triggered circuit breakers.", (6.0, 3.0, 1890.0, 18.5, 5.0, 17.0), "Upstream 3DS endpoint ReadTimeout opened breaker", "Public pattern: synchronous webhook timeout outage"),
    ("BENCH-PUB-008", "Poison-Pill Message Event Queue Jam", "fulfillment-service", "queue_backlog", "HIGH", "Malformed payloads repeatedly stalled async workers, building a 60k-message Kafka lag backlog.", (14.0, 11.0, 560.0, 4.2, 8.0, 840.0), "Worker retries stalled consumer group offset commit", "Public pattern: async poison-pill queue backlog"),
    ("BENCH-PUB-009", "Downstream Slowness Rebalance Storm", "billing-service", "queue_backlog", "HIGH", "Slow billing webhook retries pushed consumers past max.poll.interval.ms causing rebalance loops.", (12.0, 12.0, 520.0, 3.4, 6.0, 760.0), "Kafka consumer group continuous rebalance storm", "Public pattern: consumer rebalance lag incident"),
    ("BENCH-PUB-010", "Missing Composite Index Table Scan", "order-service", "slow_database_queries", "HIGH", "Reporting endpoint executed full sequential scans on orders table, saturating disk reads and latency.", (23.0, 9.0, 1310.0, 7.1, 40.0, 22.0), "Sequential scan exceeded 4s statement timeout", "Public pattern: unindexed SQL migration slowdown"),
    ("BENCH-PUB-011", "ORM N+1 Slow Query Regression", "catalog-service", "slow_database_queries", "HIGH", "ORM lazy loading triggered hundreds of sequential SQL lookups per catalog request, stalling DB reads.", (19.0, 8.0, 1180.0, 5.8, 37.0, 19.0), "Elevated slow query count saturated DB read IOPS", "Public pattern: ORM N+1 query outage"),
    ("BENCH-PUB-012", "Bad Release Canary HTTP 500 Spike", "checkout-service", "faulty_deployment", "CRITICAL", "Automated rollout of release v4.1.0 pushed an unguarded config key, spiking HTTP 500 errors to 33%.", (8.0, 5.0, 310.0, 33.0, 5.0, 10.0), "Release v4.1.0 canary triggered 5xx rollback threshold", "Public pattern: faulty release rollout outage"),
    ("BENCH-PUB-013", "Feature-Flag Default Null Dereference", "cart-service", "faulty_deployment", "CRITICAL", "Changing a feature flag default enabled an untested code path throwing null dereference errors post-deploy.", (7.0, 4.0, 280.0, 27.5, 4.0, 8.0), "Post-deploy null dereference across active pods", "Public pattern: bad flag rollout regression"),
    ("BENCH-PUB-014", "Kubernetes CoreDNS Conntrack Drop", "api-gateway", "dns_resolution_failure", "CRITICAL", "Node conntrack exhaustion dropped UDP/53 packets causing widespread SERVFAIL DNS errors.", (7.0, 3.0, 1120.0, 20.5, 3.0, 16.0), "CoreDNS UDP/53 SERVFAIL under conntrack saturation", "Public pattern: Kubernetes CoreDNS conntrack outage"),
    ("BENCH-PUB-015", "Unrotated WAL Segment Disk Full", "telemetry-ingestor", "disk_pressure", "CRITICAL", "Verbose audit logging filled persistent volumes to 99%, halting WAL appends with ENOSPC errors.", (15.0, 13.0, 720.0, 12.2, 5.0, 310.0), "ENOSPC halting WAL writes on stateful ingestor", "Public pattern: disk exhaustion / WAL halt postmortem"),
    ("BENCH-PUB-016", "Cross-AZ Fiber Degradation Packet Loss", "inventory-service", "network_packet_loss", "HIGH", "Partial optical degradation between AZs caused 3.9% packet loss and cascading gRPC timeouts.", (9.0, 4.0, 1090.0, 13.4, 14.0, 46.0), "Cross-AZ TCP retransmissions triggered gRPC drops", "Public pattern: cloud AZ packet loss degradation"),
    ("BENCH-PUB-017", "Premature JWKS Key Removal Outage", "auth-service", "auth_service_failure", "CRITICAL", "Rotating signing keys without dual-key overlap invalidated active JWT sessions with HTTP 401.", (15.0, 6.0, 410.0, 29.0, 11.0, 14.0), "JWTValidationError: prior signing kid missing", "Public pattern: JWKS rotation auth outage"),
    ("BENCH-PUB-018", "SSO Identity Provider Retry Storm", "auth-service", "auth_service_failure", "CRITICAL", "Identity provider returned HTTP 503 during certificate refresh, cascading into login failures.", (18.0, 7.0, 460.0, 25.0, 12.0, 16.0), "Auth token endpoint HTTP 503 under retry storm", "Public pattern: SSO/IdP certificate refresh outage"),
]


def build_benchmark_templates() -> list[BenchmarkTemplate]:
    """Assemble all 54 held-out benchmark incident templates deterministically."""
    templates: list[BenchmarkTemplate] = []
    idx = 1

    for (
        rc_key,
        service,
        std_desc,
        noisy_desc,
        hard_desc,
        std_log,
        deltas,
        hard_has_logs,
        hard_log,
    ) in _CONTROLLED_SPECS:
        cpu_d, mem_d, lat_d, err_d, db_d, q_d = deltas
        # Variant A: standard
        templates.append(
            BenchmarkTemplate(
                incident_id=f"BENCH-SYN-{idx:03d}",
                title=f"[Controlled/Standard] {ROOT_CAUSE_CATALOG[rc_key]} on {service}",
                description=std_desc,
                service=service,
                severity="CRITICAL" if err_d >= 13 or mem_d >= 50 else "HIGH",
                root_cause_key=rc_key,
                origin="synthetic_controlled",
                difficulty="standard",
                expected_doc_ids=REUSABLE_DOCS[rc_key],
                cpu_delta=cpu_d,
                mem_delta=mem_d,
                latency_delta=lat_d,
                error_delta=err_d,
                db_conn_delta=db_d,
                queue_delta=q_d,
                include_logs=True,
                log_level="ERROR",
                log_message=std_log,
                reference_pattern="Controlled synthetic standard variation",
            )
        )
        idx += 1

        # Variant B: noisy (adds mild confounding CPU/latency noise)
        templates.append(
            BenchmarkTemplate(
                incident_id=f"BENCH-SYN-{idx:03d}",
                title=f"[Controlled/Noisy] {ROOT_CAUSE_CATALOG[rc_key]} on {service}",
                description=noisy_desc,
                service=service,
                severity="HIGH",
                root_cause_key=rc_key,
                origin="synthetic_controlled",
                difficulty="noisy",
                expected_doc_ids=REUSABLE_DOCS[rc_key],
                cpu_delta=cpu_d * 0.85 + 14.0,
                mem_delta=mem_d * 0.85 + 8.0,
                latency_delta=lat_d * 0.90 + 180.0,
                error_delta=err_d * 0.85 + 2.0,
                db_conn_delta=db_d * 0.85 + 8.0,
                queue_delta=q_d * 0.85 + 15.0,
                include_logs=True,
                log_level="WARN",
                log_message=noisy_desc,
                reference_pattern="Controlled synthetic noisy/confounded variation",
            )
        )
        idx += 1

        # Variant C: hard (ambiguous description, weaker signal, sometimes missing logs)
        templates.append(
            BenchmarkTemplate(
                incident_id=f"BENCH-SYN-{idx:03d}",
                title=f"[Controlled/Hard] Ambiguous {service} degradation",
                description=hard_desc,
                service=service,
                severity="MEDIUM",
                root_cause_key=rc_key,
                origin="synthetic_controlled",
                difficulty="hard",
                expected_doc_ids=REUSABLE_DOCS[rc_key],
                cpu_delta=cpu_d * 0.70,
                mem_delta=mem_d * 0.70,
                latency_delta=lat_d * 0.65,
                error_delta=err_d * 0.65,
                db_conn_delta=db_d * 0.70,
                queue_delta=q_d * 0.65,
                include_logs=hard_has_logs,
                log_level="WARN",
                log_message=hard_log,
                reference_pattern="Controlled synthetic hard/ambiguous variation",
            )
        )
        idx += 1

    for (
        inc_id,
        title,
        service,
        rc_key,
        severity,
        desc,
        deltas,
        log_msg,
        ref_pattern,
    ) in _PUBLIC_INSPIRED_SPECS:
        cpu_d, mem_d, lat_d, err_d, db_d, q_d = deltas
        templates.append(
            BenchmarkTemplate(
                incident_id=inc_id,
                title=title,
                description=desc,
                service=service,
                severity=severity,
                root_cause_key=rc_key,
                origin="public_postmortem_inspired",
                difficulty="realistic",
                expected_doc_ids=REUSABLE_DOCS[rc_key],
                cpu_delta=cpu_d,
                mem_delta=mem_d,
                latency_delta=lat_d,
                error_delta=err_d,
                db_conn_delta=db_d,
                queue_delta=q_d,
                include_logs=True,
                log_level="ERROR",
                log_message=log_msg,
                reference_pattern=ref_pattern,
            )
        )

    return templates


def generate_benchmark_dataset(
    settings: Settings | None = None,
    seed: int = 2026,
    points_per_incident: int = 50,
) -> dict[str, Any]:
    """Generate and persist the 54-incident held-out benchmark under data/benchmark/."""
    cfg = settings or get_settings()
    bench_dir = cfg.data_dir / "benchmark"
    bench_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    templates = build_benchmark_templates()

    incidents: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    log_counter = 1
    metric_counter = 1

    base_start = datetime(2026, 12, 1, 10, 0, 0)
    for i, tpl in enumerate(templates):
        inc_start = base_start + timedelta(hours=i * 2)
        started_str = inc_start.strftime("%Y-%m-%dT%H:%M:%SZ")
        incidents.append(
            {
                "incident_id": tpl.incident_id,
                "title": tpl.title,
                "description": tpl.description,
                "service": tpl.service,
                "severity": tpl.severity,
                "started_at": started_str,
                "ground_truth_root_cause": tpl.root_cause_key,
                "ground_truth_label": ROOT_CAUSE_CATALOG[tpl.root_cause_key],
                "expected_doc_ids": list(tpl.expected_doc_ids),
                "origin": tpl.origin,
                "difficulty": tpl.difficulty,
                "reference_pattern": tpl.reference_pattern,
                "license_note": (
                    "Original synthetic scenario"
                    if tpl.origin == "synthetic_controlled"
                    else "Original summary inspired by publicly documented SRE postmortem pattern; no proprietary logs copied"
                ),
                "split": "evaluation_holdout",
            }
        )

        # 35 baseline + 15 incident points
        first_dt = inc_start - timedelta(minutes=35)
        for p in range(points_per_incident):
            ts_str = (first_dt + timedelta(minutes=p)).strftime("%Y-%m-%dT%H:%M:%SZ")
            is_anom = p >= 35
            ramp = min(1.0, (p - 34) / 5.0) if is_anom else 0.0
            noise_scale = 2.0 if tpl.difficulty == "noisy" else 1.0

            cpu = float(np.clip(27.0 + rng.normal(0, 3.0 * noise_scale) + ramp * tpl.cpu_delta, 2.0, 100.0))
            mem = float(np.clip(33.0 + rng.normal(0, 2.6 * noise_scale) + ramp * tpl.mem_delta, 5.0, 100.0))
            lat = float(np.clip(92.0 + rng.normal(0, 14.0 * noise_scale) + ramp * tpl.latency_delta, 15.0, 6000.0))
            err = float(np.clip(0.35 + abs(rng.normal(0, 0.3 * noise_scale)) + ramp * tpl.error_delta, 0.0, 100.0))
            db = float(np.clip(25.0 + rng.normal(0, 3.5 * noise_scale) + ramp * tpl.db_conn_delta, 1.0, 100.0))
            q = float(np.clip(11.0 + abs(rng.normal(0, 3.5 * noise_scale)) + ramp * tpl.queue_delta, 0.0, 2000.0))

            metrics.append(
                {
                    "metric_id": f"BMET-{metric_counter:04d}",
                    "incident_id": tpl.incident_id,
                    "timestamp": ts_str,
                    "service": tpl.service,
                    "cpu_utilization": round(cpu, 2),
                    "memory_utilization": round(mem, 2),
                    "request_latency_ms": round(lat, 2),
                    "http_error_rate": round(err, 2),
                    "db_connection_utilization": round(db, 2),
                    "queue_length": round(q, 2),
                    "is_anomalous_ground_truth": is_anom,
                    "telemetry_source": "synthetic",
                }
            )
            metric_counter += 1

        if tpl.include_logs and tpl.log_message:
            logs.append(
                {
                    "log_id": f"BLOG-{log_counter:04d}",
                    "incident_id": tpl.incident_id,
                    "timestamp": (inc_start + timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "service": tpl.service,
                    "level": tpl.log_level,
                    "message": tpl.log_message,
                    "stack_trace": None,
                    "error_code": None,
                    "telemetry_source": "synthetic",
                }
            )
            log_counter += 1

    (bench_dir / "incidents_54.json").write_text(json.dumps(incidents, indent=2), encoding="utf-8")
    (bench_dir / "logs_54.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
    pd.DataFrame(metrics).to_csv(bench_dir / "metrics_54.csv", index=False)

    return {
        "benchmark_dir": str(bench_dir),
        "incidents_count": len(incidents),
        "logs_count": len(logs),
        "metrics_count": len(metrics),
        "seed": seed,
    }


def load_benchmark_dataset(
    settings: Settings | None = None,
    auto_generate: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], pd.DataFrame]:
    """Load the 54-incident held-out benchmark from disk."""
    cfg = settings or get_settings()
    bench_dir = cfg.data_dir / "benchmark"
    inc_p = bench_dir / "incidents_54.json"
    log_p = bench_dir / "logs_54.json"
    met_p = bench_dir / "metrics_54.csv"

    if not (inc_p.exists() and log_p.exists() and met_p.exists()):
        if not auto_generate:
            raise FileNotFoundError("Benchmark dataset missing; run scripts/run_benchmark.py.")
        generate_benchmark_dataset(cfg)

    incidents = json.loads(inc_p.read_text(encoding="utf-8"))
    logs = json.loads(log_p.read_text(encoding="utf-8"))
    metrics_df = pd.read_csv(met_p)
    return incidents, logs, metrics_df
