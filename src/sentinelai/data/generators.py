"""Deterministic synthetic dataset generator for SentinelAI.

All generated telemetry, logs, incidents, and knowledge documents are explicitly
marked as synthetic demonstration data and seeded for exact reproducibility.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sentinelai.config import Settings, get_settings
from sentinelai.schemas import (
    ROOT_CAUSE_CATALOG,
    IncidentRecord,
    KnowledgeDocument,
    LogEntry,
    MetricPoint,
    Severity,
)


@dataclass(frozen=True)
class ScenarioBlueprint:
    """Blueprint defining deterministic signatures for a synthetic incident."""

    incident_id: str
    title: str
    description: str
    service: str
    severity: Severity
    started_at: str
    root_cause_key: str
    runbook_id: str
    historical_incident_id: str
    # Metric shifts applied during the anomalous window
    cpu_delta: float
    mem_delta: float
    latency_delta: float
    error_delta: float
    db_conn_delta: float
    queue_delta: float
    # Log templates
    error_code: str
    error_messages: tuple[str, ...]
    warn_messages: tuple[str, ...]
    stack_trace: str


SCENARIO_BLUEPRINTS: list[ScenarioBlueprint] = [
    ScenarioBlueprint(
        incident_id="INC-DEMO-001",
        title="Checkout Latency Spike at 14:05",
        description=(
            "Checkout service latency increased significantly at 14:05, with "
            "intermittent payment failures and HikariCP connection wait timeouts."
        ),
        service="checkout-service",
        severity="CRITICAL",
        started_at="2026-11-12T14:05:00Z",
        root_cause_key="db_connection_pool_exhaustion",
        runbook_id="RUNBOOK-DB-001",
        historical_incident_id="INCIDENT-004",
        cpu_delta=12.0,
        mem_delta=8.0,
        latency_delta=1450.0,
        error_delta=14.5,
        db_conn_delta=68.0,
        queue_delta=25.0,
        error_code="ERR_DB_POOL_EXHAUSTED",
        error_messages=(
            "HikariPool-1 - Connection is not available, request timed out after 3000ms (active=100/100, waiting=42)",
            "SQLTransientConnectionException: Unable to acquire JDBC Connection for checkout order persistence",
            "Checkout transaction aborted before payment confirmation due to DB pool wait timeout",
        ),
        warn_messages=(
            "HikariPool-1 connection utilization crossed 92% threshold on primary-postgres",
            "Checkout worker threads blocked waiting on DB connection acquisition",
        ),
        stack_trace=(
            "com.zaxxer.hikari.pool.HikariPool.createTimeoutException(HikariPool.java:696)\n"
            "  at checkout.repository.OrderDao.saveOrder(OrderDao.java:142)\n"
            "  at checkout.service.CheckoutOrchestrator.completePurchase(CheckoutOrchestrator.java:88)"
        ),
    ),
    ScenarioBlueprint(
        incident_id="INC-SYN-002",
        title="Recommendation Worker CPU Saturation",
        description=(
            "Recommendation API pods hit 98% CPU utilization causing severe request "
            "throttling and p99 latency spikes during catalog ranking."
        ),
        service="recommendation-service",
        severity="HIGH",
        started_at="2026-11-10T09:15:00Z",
        root_cause_key="cpu_saturation",
        runbook_id="RUNBOOK-CPU-002",
        historical_incident_id="INCIDENT-002",
        cpu_delta=66.0,
        mem_delta=6.0,
        latency_delta=780.0,
        error_delta=5.5,
        db_conn_delta=4.0,
        queue_delta=35.0,
        error_code="ERR_CPU_THROTTLE",
        error_messages=(
            "CFS quota throttling detected: 84% of periods throttled on recommendation-service",
            "Request handler deadline exceeded while computing feature matrix dot-product",
        ),
        warn_messages=(
            "CPU utilization sustained above 95% for 10 consecutive intervals",
            "Thread pool active workers saturated at 64/64 cores",
        ),
        stack_trace=(
            "concurrent.futures.TimeoutError: RankerBatchScorer exceeded 1500ms budget\n"
            "  at recommendation/scorer.py:214 in score_candidates\n"
            "  at recommendation/api.py:73 in handle_recommend"
        ),
    ),
    ScenarioBlueprint(
        incident_id="INC-SYN-003",
        title="Cart Service OOMKills and Memory Climb",
        description=(
            "Cart service heap utilization climbed monotonically until multiple "
            "containers restarted with OOMKilled exit code 137."
        ),
        service="cart-service",
        severity="CRITICAL",
        started_at="2026-11-09T18:40:00Z",
        root_cause_key="memory_leak",
        runbook_id="RUNBOOK-MEM-003",
        historical_incident_id="INCIDENT-003",
        cpu_delta=18.0,
        mem_delta=62.0,
        latency_delta=620.0,
        error_delta=9.0,
        db_conn_delta=3.0,
        queue_delta=12.0,
        error_code="ERR_OOM_KILLED",
        error_messages=(
            "java.lang.OutOfMemoryError: Java heap space in SessionCartCache",
            "Container cart-service-7f9b terminated with exit code 137 (OOMKilled)",
        ),
        warn_messages=(
            "GC pause duration exceeded 1200ms; old generation occupancy at 96%",
            "Unbounded in-memory session map reached 1.8M retained entries",
        ),
        stack_trace=(
            "java.lang.OutOfMemoryError: Java heap space\n"
            "  at java.base/java.util.HashMap.resize(HashMap.java:702)\n"
            "  at cart.cache.SessionCartStore.putSnapshot(SessionCartStore.java:94)"
        ),
    ),
    ScenarioBlueprint(
        incident_id="INC-SYN-004",
        title="Catalog Cache Miss Storm After Redis Flush",
        description=(
            "Redis cluster eviction and cache miss storm triggered a 10x surge in "
            "catalog database reads and elevated API latency."
        ),
        service="catalog-service",
        severity="HIGH",
        started_at="2026-11-08T11:20:00Z",
        root_cause_key="cache_miss_storm",
        runbook_id="RUNBOOK-CACHE-004",
        historical_incident_id="INCIDENT-001",
        cpu_delta=28.0,
        mem_delta=10.0,
        latency_delta=920.0,
        error_delta=7.2,
        db_conn_delta=45.0,
        queue_delta=18.0,
        error_code="ERR_CACHE_STAMPEDE",
        error_messages=(
            "RedisClusterError: Cache hit ratio dropped from 97.4% to 11.2% on catalog-keyspace",
            "Origin database read overload following cache miss storm on hot SKU keys",
        ),
        warn_messages=(
            "Redis evicted_keys spiked by 140,000 keys/min; connection reset by peer",
            "Fallback origin DB read concurrency surged 9x",
        ),
        stack_trace=(
            "redis.exceptions.ConnectionError: Error 104 while reading from redis-catalog:6379\n"
            "  at catalog/cache_client.py:118 in get_sku_bundle\n"
            "  at catalog/handlers.py:55 in fetch_product_page"
        ),
    ),
    ScenarioBlueprint(
        incident_id="INC-SYN-005",
        title="External Payment Gateway Upstream Timeouts",
        description=(
            "Payment service experienced 504 gateway timeouts calling upstream card "
            "processor endpoints, causing checkout confirmation failures."
        ),
        service="payment-service",
        severity="CRITICAL",
        started_at="2026-11-07T16:10:00Z",
        root_cause_key="payment_gateway_timeout",
        runbook_id="RUNBOOK-PAY-005",
        historical_incident_id="INCIDENT-005",
        cpu_delta=5.0,
        mem_delta=4.0,
        latency_delta=2100.0,
        error_delta=22.0,
        db_conn_delta=6.0,
        queue_delta=20.0,
        error_code="ERR_PAYMENT_GATEWAY_504",
        error_messages=(
            "Upstream HTTPS timeout calling https://psp-gateway.example/v2/authorize after 5000ms",
            "CircuitBreaker 'psp-authorize' transitioned to OPEN state; 24% requests failing",
        ),
        warn_messages=(
            "Payment gateway p95 round-trip latency exceeded 4800ms SLA",
            "Retry budget exhausted for card authorization webhook",
        ),
        stack_trace=(
            "httpx.ReadTimeout: timed out reading response from psp-gateway.example:443\n"
            "  at payment/gateway_client.py:167 in authorize_charge\n"
            "  at payment/processor.py:92 in execute_payment"
        ),
    ),
    ScenarioBlueprint(
        incident_id="INC-SYN-006",
        title="Order Fulfillment Async Queue Backlog",
        description=(
            "Kafka consumer lag on order-events grew past 45,000 messages due to "
            "stalled downstream webhook workers."
        ),
        service="fulfillment-service",
        severity="HIGH",
        started_at="2026-11-06T13:30:00Z",
        root_cause_key="queue_backlog",
        runbook_id="RUNBOOK-QUEUE-006",
        historical_incident_id="INCIDENT-006",
        cpu_delta=14.0,
        mem_delta=12.0,
        latency_delta=540.0,
        error_delta=3.5,
        db_conn_delta=8.0,
        queue_delta=820.0,
        error_code="ERR_QUEUE_LAG_CRITICAL",
        error_messages=(
            "Kafka consumer group fulfillment-workers rebalance loop; partition lag=48210",
            "Dead-letter queue enqueue failed: broker backpressure limit reached",
        ),
        warn_messages=(
            "Order event queue depth exceeded 800 pending batches per worker",
            "Consumer poll interval exceeded max.poll.interval.ms (300000ms)",
        ),
        stack_trace=(
            "kafka.errors.CommitFailedError: Commit cannot be completed since group rebalanced\n"
            "  at fulfillment/consumer.py:134 in process_order_batch\n"
            "  at fulfillment/worker.py:49 in run_loop"
        ),
    ),
    ScenarioBlueprint(
        incident_id="INC-SYN-007",
        title="Slow Analytical Queries Blocking Reporting DB",
        description=(
            "Unindexed full-table scan queries on orders_history saturated database "
            "IOPS and elevated read latency across checkout and reporting."
        ),
        service="order-service",
        severity="HIGH",
        started_at="2026-11-05T10:00:00Z",
        root_cause_key="slow_database_queries",
        runbook_id="RUNBOOK-SQL-007",
        historical_incident_id="INCIDENT-007",
        cpu_delta=22.0,
        mem_delta=9.0,
        latency_delta=1280.0,
        error_delta=6.8,
        db_conn_delta=38.0,
        queue_delta=22.0,
        error_code="ERR_SLOW_SQL_QUERY",
        error_messages=(
            "Query execution exceeded 4200ms: SELECT * FROM orders_history WHERE status='PENDING' ORDER BY created_at",
            "PostgreSQL sequential scan on 42M-row table orders_history holding AccessShareLock",
        ),
        warn_messages=(
            "Database slow query log recorded 184 queries > 2000ms in last 5m",
            "Read replica disk read latency climbed to 38ms",
        ),
        stack_trace=(
            "psycopg.errors.QueryCanceled: canceling statement due to statement timeout\n"
            "  at order_service/queries.py:88 in list_recent_pending_orders\n"
            "  at order_service/routes.py:112 in get_order_history"
        ),
    ),
    ScenarioBlueprint(
        incident_id="INC-SYN-008",
        title="Faulty Deployment v2.18.4 Regression in Checkout",
        description=(
            "Immediately following release v2.18.4 rollout, HTTP 500 error rate "
            "jumped to 31% due to a missing null guard in tax calculation."
        ),
        service="checkout-service",
        severity="CRITICAL",
        started_at="2026-11-04T15:02:00Z",
        root_cause_key="faulty_deployment",
        runbook_id="RUNBOOK-DEP-008",
        historical_incident_id="INCIDENT-008",
        cpu_delta=8.0,
        mem_delta=5.0,
        latency_delta=310.0,
        error_delta=31.0,
        db_conn_delta=5.0,
        queue_delta=10.0,
        error_code="ERR_RELEASE_REGRESSION",
        error_messages=(
            "Unhandled AttributeError in release v2.18.4: 'NoneType' object has no attribute 'tax_rate'",
            "Deployment rollout canary checkout-service-v2.18.4 failed health check with 31% HTTP 500",
        ),
        warn_messages=(
            "Error rate spiked 2 minutes after ArgoCD sync revision v2.18.4",
            "Canary rollback threshold (5% 5xx) breached",
        ),
        stack_trace=(
            "AttributeError: 'NoneType' object has no attribute 'tax_rate'\n"
            "  at checkout/pricing/tax_engine.py:61 in compute_regional_tax\n"
            "  at checkout/api/v2.py:129 in calculate_total"
        ),
    ),
    ScenarioBlueprint(
        incident_id="INC-SYN-009",
        title="CoreDNS Resolution Failure Between Microservices",
        description=(
            "Intermittent NXDOMAIN and SERVFAIL responses from CoreDNS disrupted "
            "service-to-service discovery across API gateway and inventory."
        ),
        service="api-gateway",
        severity="CRITICAL",
        started_at="2026-11-03T08:45:00Z",
        root_cause_key="dns_resolution_failure",
        runbook_id="RUNBOOK-DNS-009",
        historical_incident_id="INCIDENT-009",
        cpu_delta=7.0,
        mem_delta=3.0,
        latency_delta=1100.0,
        error_delta=19.5,
        db_conn_delta=2.0,
        queue_delta=15.0,
        error_code="ERR_DNS_SERVFAIL",
        error_messages=(
            "socket.gaierror: [Errno -3] Temporary failure in name resolution for inventory-svc.prod.svc.cluster.local",
            "CoreDNS upstream UDP/53 lookup returned SERVFAIL after 2000ms timeout",
        ),
        warn_messages=(
            "DNS lookup failure rate exceeded 18% across api-gateway egress sockets",
            "conntrack table utilization on kube-dns nodes reached 94%",
        ),
        stack_trace=(
            "httpx.ConnectError: [Errno -3] Temporary failure in name resolution\n"
            "  at gateway/proxy.py:203 in forward_upstream\n"
            "  at gateway/router.py:84 in dispatch_request"
        ),
    ),
    ScenarioBlueprint(
        incident_id="INC-SYN-010",
        title="Log Volume Disk Pressure on Ingestion Nodes",
        description=(
            "Unrotated debug logs filled /var/log to 98% on telemetry-ingestor, "
            "causing write failures and stalled request buffering."
        ),
        service="telemetry-ingestor",
        severity="HIGH",
        started_at="2026-11-02T22:15:00Z",
        root_cause_key="disk_pressure",
        runbook_id="RUNBOOK-DISK-010",
        historical_incident_id="INCIDENT-010",
        cpu_delta=15.0,
        mem_delta=14.0,
        latency_delta=690.0,
        error_delta=11.0,
        db_conn_delta=4.0,
        queue_delta=290.0,
        error_code="ERR_ENOSPC_DISK_FULL",
        error_messages=(
            "OSError: [Errno 28] No space left on device writing /var/log/ingestor/buffer.wal",
            "Kubernetes NodeCondition DiskPressure=True triggered pod eviction on ingestor-node-04",
        ),
        warn_messages=(
            "Root filesystem usage reached 97.8% (available: 1.1 GB)",
            "WAL fsync latency exceeded 950ms due to disk saturation",
        ),
        stack_trace=(
            "OSError: [Errno 28] No space left on device\n"
            "  at ingestor/wal_writer.py:77 in append_segment\n"
            "  at ingestor/server.py:143 in ingest_batch"
        ),
    ),
    ScenarioBlueprint(
        incident_id="INC-SYN-011",
        title="Cross-AZ Network Packet Loss Degrading Checkout",
        description=(
            "3.8% packet loss on availability-zone peering link triggered TCP "
            "retransmissions, tail latency spikes, and partial RPC drops."
        ),
        service="inventory-service",
        severity="HIGH",
        started_at="2026-11-01T12:05:00Z",
        root_cause_key="network_packet_loss",
        runbook_id="RUNBOOK-NET-011",
        historical_incident_id="INCIDENT-011",
        cpu_delta=9.0,
        mem_delta=4.0,
        latency_delta=1040.0,
        error_delta=12.4,
        db_conn_delta=14.0,
        queue_delta=45.0,
        error_code="ERR_NET_PACKET_LOSS",
        error_messages=(
            "gRPC UNAVAILABLE: TCP retransmission timeout communicating with us-east-1b peer",
            "Network probe detected 3.8% packet loss and 210ms jitter between AZ-a and AZ-b",
        ),
        warn_messages=(
            "TCP RetransSegs/s increased 14x on eth0 interface",
            "gRPC keepalive ping timeout on 28 active channels",
        ),
        stack_trace=(
            "grpc._channel._InactiveRpcError: StatusCode.UNAVAILABLE: Socket closed\n"
            "  at inventory/grpc_client.py:98 in reserve_stock\n"
            "  at inventory/api.py:64 in allocate_items"
        ),
    ),
    ScenarioBlueprint(
        incident_id="INC-SYN-012",
        title="Auth Service JWKS Signing Key Mismatch",
        description=(
            "Authentication service rejected valid bearer tokens with 401/503 errors "
            "after partial key rotation failed to propagate JWKS cache."
        ),
        service="auth-service",
        severity="CRITICAL",
        started_at="2026-10-30T17:30:00Z",
        root_cause_key="auth_service_failure",
        runbook_id="RUNBOOK-AUTH-012",
        historical_incident_id="INCIDENT-012",
        cpu_delta=16.0,
        mem_delta=6.0,
        latency_delta=410.0,
        error_delta=27.5,
        db_conn_delta=12.0,
        queue_delta=14.0,
        error_code="ERR_AUTH_JWKS_INVALID",
        error_messages=(
            "JWTValidationError: Unknown key id 'kid-2026-10b' in /.well-known/jwks.json",
            "Authentication token verification error rate surged to 28% across login and checkout",
        ),
        warn_messages=(
            "Auth identity provider /token endpoint returning HTTP 503 under retry storm",
            "JWKS cache refresh failed with signature verification mismatch",
        ),
        stack_trace=(
            "jwt.exceptions.InvalidKeyError: Signing kid not found in active JWKS set\n"
            "  at auth/verifier.py:115 in verify_access_token\n"
            "  at auth/middleware.py:42 in authenticate_request"
        ),
    ),
    # Additional realistic test scenarios so evaluation has 15 varied incidents
    ScenarioBlueprint(
        incident_id="INC-SYN-013",
        title="Checkout Payment Authorization 504 Surge",
        description=(
            "Checkout payment step failed with 504 Gateway Timeout from external PSP "
            "while database and CPU metrics remained healthy."
        ),
        service="payment-service",
        severity="CRITICAL",
        started_at="2026-10-28T19:45:00Z",
        root_cause_key="payment_gateway_timeout",
        runbook_id="RUNBOOK-PAY-005",
        historical_incident_id="INCIDENT-005",
        cpu_delta=4.0,
        mem_delta=3.0,
        latency_delta=1950.0,
        error_delta=20.0,
        db_conn_delta=5.0,
        queue_delta=16.0,
        error_code="ERR_PAYMENT_GATEWAY_504",
        error_messages=(
            "PSP gateway read timeout after 5000ms during 3DSecure settlement",
            "Payment circuit breaker opened due to consecutive upstream 504 errors",
        ),
        warn_messages=(
            "Upstream PSP p99 latency crossed 4.9s",
            "Payment webhook retries piling up",
        ),
        stack_trace=(
            "httpx.ReadTimeout: upstream psp-gateway timed out\n"
            "  at payment/gateway_client.py:170 in settle_charge"
        ),
    ),
    ScenarioBlueprint(
        incident_id="INC-SYN-014",
        title="Order Service Connection Pool Saturation",
        description=(
            "Order service exhausted its PostgreSQL connection pool after long-held "
            "transactions stalled connection return."
        ),
        service="order-service",
        severity="HIGH",
        started_at="2026-10-25T11:10:00Z",
        root_cause_key="db_connection_pool_exhaustion",
        runbook_id="RUNBOOK-DB-001",
        historical_incident_id="INCIDENT-004",
        cpu_delta=10.0,
        mem_delta=7.0,
        latency_delta=1320.0,
        error_delta=13.0,
        db_conn_delta=66.0,
        queue_delta=18.0,
        error_code="ERR_DB_POOL_EXHAUSTED",
        error_messages=(
            "HikariPool-2 - Connection is not available, request timed out after 3000ms",
            "DB connection pool active=100/100 exhausted on order-db-primary",
        ),
        warn_messages=(
            "Database connection utilization reached 96%",
            "Pending JDBC connection waiters exceeded 35 threads",
        ),
        stack_trace=(
            "SQLTransientConnectionException: Connection is not available\n"
            "  at order/repo.py:102 in acquire_connection"
        ),
    ),
    ScenarioBlueprint(
        incident_id="INC-SYN-015",
        title="Search Service Cache Stampede Latency Spike",
        description=(
            "Search index cache expiration aligned across nodes triggered a cache miss "
            "storm and overwhelmed backend catalog queries."
        ),
        service="catalog-service",
        severity="HIGH",
        started_at="2026-10-22T15:50:00Z",
        root_cause_key="cache_miss_storm",
        runbook_id="RUNBOOK-CACHE-004",
        historical_incident_id="INCIDENT-001",
        cpu_delta=25.0,
        mem_delta=8.0,
        latency_delta=880.0,
        error_delta=6.5,
        db_conn_delta=42.0,
        queue_delta=20.0,
        error_code="ERR_CACHE_STAMPEDE",
        error_messages=(
            "Cache hit ratio fell below 15% after synchronized TTL expiration",
            "Redis keyspace miss storm routing full traffic to origin DB",
        ),
        warn_messages=(
            "Redis cache misses spiked 12x over baseline",
            "Origin DB read pool elevated due to cache miss storm",
        ),
        stack_trace=(
            "CacheMissStormError: Origin fallback throttled\n"
            "  at catalog/cache_client.py:124 in fetch_with_lock"
        ),
    ),
]


def _build_knowledge_documents() -> list[KnowledgeDocument]:
    """Create 12 deterministic runbooks and 12 historical incident postmortems."""
    runbooks_specs: list[tuple[str, str, str, Severity, str, RiskLevelLiteral, list[str], str]] = [
        (
            "RUNBOOK-DB-001",
            "Runbook: Database Connection Pool Exhaustion Mitigation",
            "checkout-service",
            "CRITICAL",
            "db_connection_pool_exhaustion",
            "MEDIUM",
            [
                "Inspect active DB pool metrics (active, idle, waiting threads) in HikariCP/pgBouncer.",
                "Identify long-running or idle-in-transaction queries via pg_stat_activity.",
                "Terminate stuck transactions and temporarily increase max_pool_size within DB max_connections.",
                "Enforce connection acquisition timeout and circuit breaking on checkout DB calls.",
            ],
            (
                "Symptoms: Rapid spike in request latency (>1000ms), HikariPool connection timeout errors, "
                "db_connection_utilization >= 90%, and intermittent HTTP 5xx errors in checkout/order flows. "
                "Root Cause: Application threads exhaust the bounded JDBC/SQLAlchemy pool while transactions "
                "remain open during slow downstream calls or unclosed sessions. "
                "Verification: Confirm active connections equal max_pool_size while CPU remains moderate."
            ),
        ),
        (
            "RUNBOOK-CPU-002",
            "Runbook: Service CPU Saturation and CFS Throttling",
            "recommendation-service",
            "HIGH",
            "cpu_saturation",
            "LOW",
            [
                "Inspect pod CPU utilization and Linux CFS throttling counters.",
                "Capture CPU flamegraph / pprof profile to isolate hot loops or regex/matrix bottlenecks.",
                "Scale HorizontalPodAutoscaler replicas and raise CPU limits if quota-throttled.",
                "Enable adaptive load shedding for non-critical ranking features.",
            ],
            (
                "Symptoms: CPU utilization sustained >90%, CFS quota throttling warnings, rising request "
                "latency and thread-pool queuing. Database connection usage stays near baseline. "
                "Mitigation: Horizontal scaling and algorithmic hot-path optimization."
            ),
        ),
        (
            "RUNBOOK-MEM-003",
            "Runbook: Memory Leak and OOMKill Recovery",
            "cart-service",
            "CRITICAL",
            "memory_leak",
            "MEDIUM",
            [
                "Check container exit codes for 137 (OOMKilled) and JVM/Python GC pause metrics.",
                "Capture heap dump before restarting affected pods for retention analysis.",
                "Perform rolling pod restart to restore healthy memory headroom.",
                "Bound in-memory caches with LRU eviction and strict TTL.",
            ],
            (
                "Symptoms: Monotonic memory_utilization climb past 90%, frequent full GC pauses, "
                "OutOfMemoryError stack traces, and pod restarts with exit code 137. "
                "Mitigation: Rolling restart paired with bounded cache eviction."
            ),
        ),
        (
            "RUNBOOK-CACHE-004",
            "Runbook: Cache Failure and Cache Miss Storm (Stampede)",
            "catalog-service",
            "HIGH",
            "cache_miss_storm",
            "MEDIUM",
            [
                "Verify Redis cluster health, evicted_keys rate, and cache hit ratio.",
                "Enable request coalescing / singleflight locking for hot SKU keys.",
                "Stagger cache TTLs with randomized jitter to prevent synchronized expiry.",
                "Pre-warm critical catalog keys before restoring full origin traffic.",
            ],
            (
                "Symptoms: Cache hit ratio collapses below 25%, Redis connection resets or high evictions, "
                "sharp surge in origin DB read connections and elevated catalog latency. "
                "Mitigation: Singleflight stampede protection and jittered TTL warming."
            ),
        ),
        (
            "RUNBOOK-PAY-005",
            "Runbook: External Payment Gateway Timeout Handling",
            "payment-service",
            "CRITICAL",
            "payment_gateway_timeout",
            "HIGH",
            [
                "Check external PSP status page and upstream 504/ReadTimeout telemetry.",
                "Verify circuit breaker state and enforce bounded client timeouts (<=3s).",
                "Failover traffic to secondary payment processor if multi-PSP routing is enabled.",
                "Queue idempotent retry notifications and alert finance/on-call lead.",
            ],
            (
                "Symptoms: Extreme request latency (>1500ms), HTTP 504 / ReadTimeout logs calling external "
                "payment gateway, high error rate, while local CPU, memory, and DB pool remain healthy. "
                "Mitigation: Circuit breaking and secondary PSP failover."
            ),
        ),
        (
            "RUNBOOK-QUEUE-006",
            "Runbook: Async Message Queue Backlog Remediation",
            "fulfillment-service",
            "HIGH",
            "queue_backlog",
            "LOW",
            [
                "Inspect Kafka/SQS consumer lag per partition and rebalance frequency.",
                "Increase consumer worker concurrency up to partition count.",
                "Route poison-pill messages to dead-letter queue (DLQ) to unblock consumers.",
                "Tune max.poll.interval.ms and batch processing timeout.",
            ],
            (
                "Symptoms: Queue length spikes dramatically (>500), Kafka CommitFailedError or rebalance loops, "
                "delayed downstream order fulfillment without immediate CPU/memory exhaustion."
            ),
        ),
        (
            "RUNBOOK-SQL-007",
            "Runbook: Slow Database Queries and Lock Contention",
            "order-service",
            "HIGH",
            "slow_database_queries",
            "MEDIUM",
            [
                "Query pg_stat_statements for top queries by total_exec_time and rows scanned.",
                "Run EXPLAIN ANALYZE on offending queries to detect missing indexes / sequential scans.",
                "Add statement_timeout guardrails and route analytical reads to read replicas.",
                "Create missing composite index CONCURRENTLY during low-traffic window.",
            ],
            (
                "Symptoms: Elevated request latency, QueryCanceled / statement timeout logs, sequential "
                "scans on multi-million-row tables, moderate-to-high DB connection occupancy."
            ),
        ),
        (
            "RUNBOOK-DEP-008",
            "Runbook: Faulty Software Deployment Rollback",
            "checkout-service",
            "CRITICAL",
            "faulty_deployment",
            "HIGH",
            [
                "Correlate error spike timestamp with recent CI/CD or ArgoCD deployment revision.",
                "Inspect new unhandled exceptions in canary/production logs.",
                "Initiate controlled rollback to last known good release tag (requires human approval).",
                "Verify 5xx error rate returns to <0.5% post-rollback before closing incident.",
            ],
            (
                "Symptoms: Sudden HTTP 500 error spike (>15%) immediately after release rollout, "
                "new deterministic code exceptions (AttributeError/NullPointerException), minimal CPU/DB saturation."
            ),
        ),
        (
            "RUNBOOK-DNS-009",
            "Runbook: CoreDNS and Service Discovery Failure",
            "api-gateway",
            "CRITICAL",
            "dns_resolution_failure",
            "HIGH",
            [
                "Check CoreDNS pod health, latency, and SERVFAIL/NXDOMAIN metrics.",
                "Inspect node conntrack table utilization and UDP socket drops.",
                "Enable NodeLocal DNSCache or restart degraded CoreDNS replicas.",
                "Verify inter-service name resolution across namespaces.",
            ],
            (
                "Symptoms: socket.gaierror / Temporary failure in name resolution, SERVFAIL responses, "
                "high HTTP error rates across upstream proxies despite healthy backend pods."
            ),
        ),
        (
            "RUNBOOK-DISK-010",
            "Runbook: Disk Pressure and Log Partition Exhaustion",
            "telemetry-ingestor",
            "HIGH",
            "disk_pressure",
            "MEDIUM",
            [
                "Inspect df -h and inode utilization on affected host volumes.",
                "Identify runaway log files or uncompacted WAL segments.",
                "Force logrotate / archive cold segments to object storage (never delete active WAL blindly).",
                "Resize persistent volume or enable automated disk-usage alerts at 80%.",
            ],
            (
                "Symptoms: Errno 28 No space left on device, Kubernetes DiskPressure=True node taint, "
                "elevated disk fsync latency and ingestion queue buildup."
            ),
        ),
        (
            "RUNBOOK-NET-011",
            "Runbook: Cross-AZ Network Packet Loss Triage",
            "inventory-service",
            "HIGH",
            "network_packet_loss",
            "HIGH",
            [
                "Run packet loss and MTU path checks between affected availability zones.",
                "Inspect TCP RetransSegs/s and gRPC UNAVAILABLE error spikes.",
                "Shift latency-sensitive traffic to healthy availability zones via load balancer weights.",
                "Escalate underlying VPC/peering degradation to cloud infrastructure team.",
            ],
            (
                "Symptoms: High tail latency, TCP retransmission surges, gRPC UNAVAILABLE / socket closed "
                "errors across availability zones while CPU and memory stay normal."
            ),
        ),
        (
            "RUNBOOK-AUTH-012",
            "Runbook: Authentication Service & JWKS Key Rotation Failure",
            "auth-service",
            "CRITICAL",
            "auth_service_failure",
            "HIGH",
            [
                "Inspect auth-service /token and /.well-known/jwks.json responses.",
                "Verify active signing key IDs (kid) match distributed verifier caches.",
                "Restore previous valid JWKS public key alongside new key for dual-key grace period.",
                "Invalidate stale verifier caches and monitor 401/503 rates.",
            ],
            (
                "Symptoms: Sharp spike in 401/503 authentication errors, JWTValidationError for unknown kid, "
                "impacting login and authenticated checkout requests."
            ),
        ),
    ]

    historical_specs: list[tuple[str, str, str, Severity, str, str, list[str]]] = [
        (
            "INCIDENT-001",
            "Postmortem INCIDENT-001: Black Friday Catalog Redis Eviction Storm",
            "catalog-service",
            "HIGH",
            "cache_miss_storm",
            (
                "SYNTHETIC POSTMORTEM: A bulk TTL expiration flushed 80% of catalog SKU keys simultaneously, "
                "dropping cache hit rate to 12% and overloading origin DB reads. Fixed via singleflight "
                "locking and +/-15% TTL jitter."
            ),
            ["Implement singleflight key coalescing", "Add randomized TTL jitter"],
        ),
        (
            "INCIDENT-002",
            "Postmortem INCIDENT-002: Recommendation Scorer CPU Throttling Outage",
            "recommendation-service",
            "HIGH",
            "cpu_saturation",
            (
                "SYNTHETIC POSTMORTEM: Unbounded batch matrix scoring saturated pod CPU quotas (99%), "
                "causing CFS throttling and 800ms latency spikes. Resolved by scaling replicas and "
                "capping per-request candidate count."
            ),
            ["Scale recommendation pods", "Cap candidate scoring batch size"],
        ),
        (
            "INCIDENT-003",
            "Postmortem INCIDENT-003: Cart Session Map Memory Leak OOMKill",
            "cart-service",
            "CRITICAL",
            "memory_leak",
            (
                "SYNTHETIC POSTMORTEM: A refactor removed expiration from SessionCartStore HashMap, "
                "leading to steady heap growth and exit code 137 OOMKills every 4 hours. Resolved by "
                "enforcing Caffeine bounded LRU cache."
            ),
            ["Perform rolling pod restart", "Deploy bounded LRU cache with TTL"],
        ),
        (
            "INCIDENT-004",
            "Postmortem INCIDENT-004: Checkout Service HikariCP Pool Exhaustion",
            "checkout-service",
            "CRITICAL",
            "db_connection_pool_exhaustion",
            (
                "SYNTHETIC POSTMORTEM: During peak checkout traffic, held transactions inside OrderDao "
                "exhausted all 100 HikariCP connections, driving checkout latency above 1500ms and "
                "causing intermittent payment failures before commit. Resolved by terminating idle-in-tx "
                "sessions, tuning pool timeout, and moving external calls outside DB transactions."
            ),
            [
                "Terminate idle-in-transaction DB sessions",
                "Move external calls outside DB transaction boundaries",
                "Tune HikariCP max_pool_size and leakDetectionThreshold",
            ],
        ),
        (
            "INCIDENT-005",
            "Postmortem INCIDENT-005: Upstream Card Processor 504 Timeout Cascade",
            "payment-service",
            "CRITICAL",
            "payment_gateway_timeout",
            (
                "SYNTHETIC POSTMORTEM: External PSP regional degradation caused 5000ms read timeouts, "
                "exhausting payment worker threads until circuit breaker failover routed traffic to "
                "secondary processor."
            ),
            ["Trip circuit breaker to secondary PSP", "Reduce HTTP read timeout to 3000ms"],
        ),
        (
            "INCIDENT-006",
            "Postmortem INCIDENT-006: Fulfillment Kafka Consumer Rebalance Storm",
            "fulfillment-service",
            "HIGH",
            "queue_backlog",
            (
                "SYNTHETIC POSTMORTEM: Slow downstream shipping webhook calls exceeded max.poll.interval.ms, "
                "causing continuous Kafka consumer rebalances and a 50k message queue backlog."
            ),
            ["Scale consumer workers", "Isolate slow messages to DLQ"],
        ),
        (
            "INCIDENT-007",
            "Postmortem INCIDENT-007: Unindexed Orders Query Table Scan Incident",
            "order-service",
            "HIGH",
            "slow_database_queries",
            (
                "SYNTHETIC POSTMORTEM: A new admin filter ran sequential scans over 42M order rows, "
                "saturating DB I/O and delaying checkout reads. Resolved with composite index and "
                "statement_timeout=3000ms."
            ),
            ["Add composite index concurrently", "Route reporting queries to read replica"],
        ),
        (
            "INCIDENT-008",
            "Postmortem INCIDENT-008: Checkout v2.14 Null Tax Config Regression",
            "checkout-service",
            "CRITICAL",
            "faulty_deployment",
            (
                "SYNTHETIC POSTMORTEM: Release v2.14 introduced an unguarded null dereference in "
                "tax calculation for international orders, spiking 5xx errors to 28% immediately "
                "after deployment. Resolved by immediate ArgoCD rollback."
            ),
            ["Rollback deployment to previous stable tag", "Add regression unit test for null region"],
        ),
        (
            "INCIDENT-009",
            "Postmortem INCIDENT-009: CoreDNS Conntrack Exhaustion SERVFAIL",
            "api-gateway",
            "CRITICAL",
            "dns_resolution_failure",
            (
                "SYNTHETIC POSTMORTEM: Conntrack table saturation dropped UDP/53 DNS queries across "
                "gateway pods, producing intermittent Temporary failure in name resolution errors."
            ),
            ["Deploy NodeLocal DNSCache", "Restart unhealthy CoreDNS pods"],
        ),
        (
            "INCIDENT-010",
            "Postmortem INCIDENT-010: Telemetry Ingestor Disk Full WAL Halt",
            "telemetry-ingestor",
            "HIGH",
            "disk_pressure",
            (
                "SYNTHETIC POSTMORTEM: Debug logging left enabled filled /var/log to 99%, halting "
                "WAL segment appends with ENOSPC. Resolved by rotating logs and capping retention."
            ),
            ["Rotate and archive stale logs", "Cap debug logging in production"],
        ),
        (
            "INCIDENT-011",
            "Postmortem INCIDENT-011: Cross-AZ Peering Packet Loss Degradation",
            "inventory-service",
            "HIGH",
            "network_packet_loss",
            (
                "SYNTHETIC POSTMORTEM: 3.5% packet loss across AZ-b link triggered TCP retransmissions "
                "and gRPC UNAVAILABLE errors in inventory reservations."
            ),
            ["Shift load balancer weights away from degraded AZ", "Escalate VPC link health"],
        ),
        (
            "INCIDENT-012",
            "Postmortem INCIDENT-012: Auth JWKS Rotation Outage",
            "auth-service",
            "CRITICAL",
            "auth_service_failure",
            (
                "SYNTHETIC POSTMORTEM: Premature removal of prior signing kid during JWKS key rotation "
                "invalidated active user sessions until dual-key publication was restored."
            ),
            ["Re-publish prior JWKS public key", "Enforce 24h key overlap window"],
        ),
    ]

    rc_to_incident_type: dict[str, str] = {
        "db_connection_pool_exhaustion": "database",
        "slow_database_queries": "database",
        "cpu_saturation": "compute",
        "memory_leak": "memory",
        "cache_miss_storm": "caching",
        "payment_gateway_timeout": "external_dependency",
        "queue_backlog": "messaging",
        "faulty_deployment": "deployment",
        "dns_resolution_failure": "network",
        "network_packet_loss": "network",
        "disk_pressure": "storage",
        "auth_service_failure": "authentication",
    }

    docs: list[KnowledgeDocument] = []
    for i, (doc_id, title, service, severity, rc_key, risk, steps, body) in enumerate(runbooks_specs, start=1):
        docs.append(
            KnowledgeDocument(
                doc_id=doc_id,
                doc_type="runbook",
                title=title,
                service=service,
                severity=severity,
                incident_type=rc_to_incident_type.get(rc_key, "general"),
                doc_date=f"2026-09-{min(28, i * 2):02d}",
                root_cause_key=rc_key,
                source=f"knowledge/runbooks/{doc_id}.md",
                content=f"[SYNTHETIC DEMO RUNBOOK] {title}\nService: {service}\nSeverity: {severity}\n{body}",
                remediation_steps=steps,
                risk_level=risk,
                is_synthetic=True,
            )
        )

    for i, (doc_id, title, service, severity, rc_key, body, steps) in enumerate(historical_specs, start=1):
        docs.append(
            KnowledgeDocument(
                doc_id=doc_id,
                doc_type="historical_incident",
                title=title,
                service=service,
                severity=severity,
                incident_type=rc_to_incident_type.get(rc_key, "general"),
                doc_date=f"2026-10-{min(28, i * 2):02d}",
                root_cause_key=rc_key,
                source=f"knowledge/incidents/{doc_id}.md",
                content=f"{title}\nService: {service}\nSeverity: {severity}\n{body}",
                remediation_steps=steps,
                risk_level="MEDIUM",
                is_synthetic=True,
            )
        )

    # Additional document types for Day 2 multi-source RAG:
    # technical_doc, log_pattern, and incident_record
    extra_docs_specs: list[tuple[str, Any, str, str, Severity, str, str, str, list[str]]] = [
        (
            "TECHDOC-DB-001",
            "technical_doc",
            "Architecture Guide: Checkout HikariCP & PostgreSQL Connection Sizing",
            "checkout-service",
            "HIGH",
            "2026-08-15",
            "db_connection_pool_exhaustion",
            (
                "SYNTHETIC TECHNICAL DOC: Checkout uses HikariCP with maximumPoolSize=100, connectionTimeout=3000ms, "
                "and leakDetectionThreshold=10000ms. Never invoke external payment HTTP APIs while holding an open "
                "JDBC transaction, or pool waiters will spike and abort order commits."
            ),
            ["Keep DB transactions short-lived", "Use leakDetectionThreshold alerts"],
        ),
        (
            "TECHDOC-PAY-002",
            "technical_doc",
            "Architecture Guide: Payment Service Circuit Breakers & Timeouts",
            "payment-service",
            "CRITICAL",
            "2026-08-22",
            "payment_gateway_timeout",
            (
                "SYNTHETIC TECHNICAL DOC: Payment calls external PSP APIs with Resilience4j circuit breakers "
                "(failureRateThreshold=25%, waitDurationInOpenState=30s) and bounded 3000ms read timeouts."
            ),
            ["Verify secondary PSP failover routing", "Enforce idempotency keys on retries"],
        ),
        (
            "TECHDOC-CACHE-003",
            "technical_doc",
            "Architecture Guide: Catalog Redis Stampede Protection",
            "catalog-service",
            "HIGH",
            "2026-09-05",
            "cache_miss_storm",
            (
                "SYNTHETIC TECHNICAL DOC: Catalog SKU lookups rely on Valkey/Redis with randomized TTL jitter "
                "(+/-15%) and singleflight locking to protect the origin database during cache eviction storms."
            ),
            ["Enable singleflight coalescing", "Monitor evicted_keys/min"],
        ),
        (
            "LOGPAT-DB-001",
            "log_pattern",
            "Log Signature Reference: HikariPool Exhaustion Errors",
            "checkout-service",
            "CRITICAL",
            "2026-10-18",
            "db_connection_pool_exhaustion",
            (
                "SYNTHETIC LOG PATTERN: ERR_DB_POOL_EXHAUSTED — 'HikariPool-1 - Connection is not available, "
                "request timed out after 3000ms' / 'SQLTransientConnectionException: Unable to acquire JDBC Connection'."
            ),
            ["Check pg_stat_activity idle-in-transaction count"],
        ),
        (
            "LOGPAT-PAY-002",
            "log_pattern",
            "Log Signature Reference: Upstream PSP 504 ReadTimeout",
            "payment-service",
            "CRITICAL",
            "2026-10-20",
            "payment_gateway_timeout",
            (
                "SYNTHETIC LOG PATTERN: ERR_PAYMENT_GATEWAY_504 — 'httpx.ReadTimeout: timed out reading response "
                "from psp-gateway.example:443' / 'CircuitBreaker psp-authorize transitioned to OPEN'."
            ),
            ["Inspect upstream PSP status and latency histogram"],
        ),
        (
            "LOGPAT-DNS-003",
            "log_pattern",
            "Log Signature Reference: CoreDNS SERVFAIL & gaierror",
            "api-gateway",
            "CRITICAL",
            "2026-10-24",
            "dns_resolution_failure",
            (
                "SYNTHETIC LOG PATTERN: ERR_DNS_SERVFAIL — 'socket.gaierror: [Errno -3] Temporary failure in "
                "name resolution' / 'CoreDNS upstream UDP/53 lookup returned SERVFAIL'."
            ),
            ["Check CoreDNS pods and conntrack saturation"],
        ),
        (
            "INCREC-001",
            "incident_record",
            "Structured Incident Record: Checkout DB Pool Saturation (Nov 2026)",
            "checkout-service",
            "CRITICAL",
            "2026-11-12",
            "db_connection_pool_exhaustion",
            (
                "SYNTHETIC INCIDENT RECORD: Ticket=SR-2026-441, MTTR=24m, RootCause=db_connection_pool_exhaustion, "
                "Trigger=long-running transaction lock during peak checkout load, Resolution=terminated idle tx + tuned pool."
            ),
            ["Terminate idle-in-transaction sessions", "Review transaction scope"],
        ),
        (
            "INCREC-002",
            "incident_record",
            "Structured Incident Record: Recommendation CPU Quota Throttling",
            "recommendation-service",
            "HIGH",
            "2026-11-10",
            "cpu_saturation",
            (
                "SYNTHETIC INCIDENT RECORD: Ticket=SR-2026-419, MTTR=18m, RootCause=cpu_saturation, "
                "Trigger=batch scoring burst exceeded CFS quota, Resolution=HPA scale-out and batch cap."
            ),
            ["Scale replicas horizontally", "Review CPU request/limit ratios"],
        ),
        (
            "INCREC-003",
            "incident_record",
            "Structured Incident Record: Faulty Release v2.18 Tax Regression",
            "checkout-service",
            "CRITICAL",
            "2026-11-04",
            "faulty_deployment",
            (
                "SYNTHETIC INCIDENT RECORD: Ticket=SR-2026-388, MTTR=9m, RootCause=faulty_deployment, "
                "Trigger=missing null guard in tax_engine.py, Resolution=immediate canary rollback."
            ),
            ["Rollback release tag after human approval", "Add regression unit test"],
        ),
    ]

    for doc_id, d_type, title, service, severity, d_date, rc_key, body, steps in extra_docs_specs:
        docs.append(
            KnowledgeDocument(
                doc_id=doc_id,
                doc_type=d_type,
                title=title,
                service=service,
                severity=severity,
                incident_type=rc_to_incident_type.get(rc_key, "general"),
                doc_date=d_date,
                root_cause_key=rc_key,
                source=f"knowledge/{d_type}/{doc_id}.md",
                content=f"{title}\nService: {service}\nSeverity: {severity}\nDate: {d_date}\n{body}",
                remediation_steps=steps,
                risk_level="MEDIUM",
                is_synthetic=True,
            )
        )
    return docs


# Helper type alias for clarity
RiskLevelLiteral = Any


def generate_all_datasets(
    settings: Settings | None = None,
    seed: int | None = None,
    points_per_incident: int = 60,
) -> dict[str, Any]:
    """Generate deterministic synthetic incidents, logs, metrics, and knowledge docs."""
    cfg = settings or get_settings()
    cfg.ensure_directories()
    active_seed = cfg.random_seed if seed is None else seed

    rng = np.random.default_rng(active_seed)
    py_rng = random.Random(active_seed)

    incidents: list[IncidentRecord] = []
    all_logs: list[LogEntry] = []
    all_metrics: list[MetricPoint] = []

    log_counter = 1
    metric_counter = 1

    for bp in SCENARIO_BLUEPRINTS:
        incidents.append(
            IncidentRecord(
                incident_id=bp.incident_id,
                title=bp.title,
                description=bp.description,
                service=bp.service,
                severity=bp.severity,
                started_at=bp.started_at,
                ground_truth_root_cause=bp.root_cause_key,
                ground_truth_label=ROOT_CAUSE_CATALOG[bp.root_cause_key],
                expected_doc_ids=[bp.runbook_id, bp.historical_incident_id],
                is_synthetic=True,
            )
        )

        start_dt = datetime.fromisoformat(bp.started_at.replace("Z", "+00:00"))
        # Timeline: 40 minutes baseline before start, 20 minutes during incident
        first_point_dt = start_dt - timedelta(minutes=40)

        for idx in range(points_per_incident):
            ts_dt = first_point_dt + timedelta(minutes=idx)
            ts_str = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            is_anom = idx >= 40
            # Ramp factor makes leaks and gradual degradations realistic
            ramp = min(1.0, (idx - 39) / 5.0) if is_anom else 0.0
            if bp.root_cause_key == "memory_leak" and is_anom:
                ramp = min(1.0, (idx - 39) / 14.0)

            cpu = float(np.clip(28.0 + rng.normal(0, 3.2) + ramp * bp.cpu_delta, 2.0, 100.0))
            mem = float(np.clip(34.0 + rng.normal(0, 2.5) + ramp * bp.mem_delta, 5.0, 100.0))
            lat = float(np.clip(95.0 + rng.normal(0, 12.0) + ramp * bp.latency_delta, 15.0, 6000.0))
            err = float(np.clip(0.35 + abs(rng.normal(0, 0.25)) + ramp * bp.error_delta, 0.0, 100.0))
            db_conn = float(
                np.clip(26.0 + rng.normal(0, 3.5) + ramp * bp.db_conn_delta, 1.0, 100.0)
            )
            queue_len = float(
                np.clip(12.0 + abs(rng.normal(0, 3.0)) + ramp * bp.queue_delta, 0.0, 2000.0)
            )

            all_metrics.append(
                MetricPoint(
                    metric_id=f"METRIC-{metric_counter:03d}",
                    incident_id=bp.incident_id,
                    timestamp=ts_str,
                    service=bp.service,
                    cpu_utilization=round(cpu, 2),
                    memory_utilization=round(mem, 2),
                    request_latency_ms=round(lat, 2),
                    http_error_rate=round(err, 2),
                    db_connection_utilization=round(db_conn, 2),
                    queue_length=round(queue_len, 2),
                    is_anomalous_ground_truth=is_anom,
                )
            )
            metric_counter += 1

        # Deterministic logs: 2 baseline INFO, 2 WARN, 3 ERROR/FATAL
        baseline_ts = (start_dt - timedelta(minutes=12)).strftime("%Y-%m-%dT%H:%M:%SZ")
        all_logs.append(
            LogEntry(
                log_id=f"LOG-{log_counter:03d}",
                incident_id=bp.incident_id,
                timestamp=baseline_ts,
                service=bp.service,
                level="INFO",
                message=f"[SYNTHETIC] Routine health check passed for {bp.service}; baseline p95=102ms",
                stack_trace=None,
                error_code=None,
            )
        )
        log_counter += 1

        for w_idx, w_msg in enumerate(bp.warn_messages):
            w_ts = (start_dt + timedelta(minutes=w_idx)).strftime("%Y-%m-%dT%H:%M:%SZ")
            all_logs.append(
                LogEntry(
                    log_id=f"LOG-{log_counter:03d}",
                    incident_id=bp.incident_id,
                    timestamp=w_ts,
                    service=bp.service,
                    level="WARN",
                    message=w_msg,
                    stack_trace=None,
                    error_code=bp.error_code,
                )
            )
            log_counter += 1

        for e_idx, e_msg in enumerate(bp.error_messages):
            e_ts = (start_dt + timedelta(minutes=2 + e_idx * 2)).strftime("%Y-%m-%dT%H:%M:%SZ")
            lvl = "FATAL" if (e_idx == 0 and bp.severity == "CRITICAL") else "ERROR"
            all_logs.append(
                LogEntry(
                    log_id=f"LOG-{log_counter:03d}",
                    incident_id=bp.incident_id,
                    timestamp=e_ts,
                    service=bp.service,
                    level=lvl,
                    message=e_msg,
                    stack_trace=bp.stack_trace if e_idx == 0 else None,
                    error_code=bp.error_code,
                )
            )
            log_counter += 1

    # Shuffle-free deterministic ordering, plus confirm py_rng usage if needed
    _ = py_rng.random()

    knowledge_docs = _build_knowledge_documents()

    # Persist files cleanly
    incidents_path = cfg.demo_data_dir / "incidents.json"
    logs_path = cfg.demo_data_dir / "logs.json"
    metrics_path = cfg.demo_data_dir / "metrics.csv"
    knowledge_path = cfg.knowledge_dir / "knowledge_docs.json"

    incidents_path.write_text(
        json.dumps([i.model_dump() for i in incidents], indent=2), encoding="utf-8"
    )
    logs_path.write_text(
        json.dumps([l.model_dump() for l in all_logs], indent=2), encoding="utf-8"
    )
    pd.DataFrame([m.model_dump() for m in all_metrics]).to_csv(metrics_path, index=False)
    knowledge_path.write_text(
        json.dumps([d.model_dump() for d in knowledge_docs], indent=2), encoding="utf-8"
    )

    return {
        "incidents": incidents,
        "logs": all_logs,
        "metrics": all_metrics,
        "knowledge_docs": knowledge_docs,
        "paths": {
            "incidents": str(incidents_path),
            "logs": str(logs_path),
            "metrics": str(metrics_path),
            "knowledge_docs": str(knowledge_path),
        },
    }


def load_demo_datasets(
    settings: Settings | None = None, auto_seed: bool = True
) -> tuple[list[IncidentRecord], list[LogEntry], pd.DataFrame]:
    """Load synthetic incidents, logs, and metrics from disk (auto-seeding if missing)."""
    cfg = settings or get_settings()
    incidents_path = cfg.demo_data_dir / "incidents.json"
    logs_path = cfg.demo_data_dir / "logs.json"
    metrics_path = cfg.demo_data_dir / "metrics.csv"

    if not (incidents_path.exists() and logs_path.exists() and metrics_path.exists()):
        if not auto_seed:
            raise FileNotFoundError(
                "Synthetic demo data not found. Run `python scripts/seed_data.py` first."
            )
        generate_all_datasets(cfg)

    incidents_raw = json.loads(incidents_path.read_text(encoding="utf-8"))
    logs_raw = json.loads(logs_path.read_text(encoding="utf-8"))
    metrics_df = pd.read_csv(metrics_path)

    incidents = [IncidentRecord(**item) for item in incidents_raw]
    logs = [LogEntry(**item) for item in logs_raw]
    return incidents, logs, metrics_df


def load_knowledge_documents(
    settings: Settings | None = None, auto_seed: bool = True
) -> list[KnowledgeDocument]:
    """Load runbook and historical incident documents from disk."""
    cfg = settings or get_settings()
    knowledge_path = cfg.knowledge_dir / "knowledge_docs.json"
    if not knowledge_path.exists():
        if not auto_seed:
            raise FileNotFoundError(
                "Knowledge base documents not found. Run `python scripts/seed_data.py` first."
            )
        generate_all_datasets(cfg)

    raw = json.loads(knowledge_path.read_text(encoding="utf-8"))
    return [KnowledgeDocument(**item) for item in raw]
