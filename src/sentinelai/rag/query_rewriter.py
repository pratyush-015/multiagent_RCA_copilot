"""SRE query rewriting for improved recall across jargon, acronyms, and error codes."""

from __future__ import annotations

import re

SRE_SYNONYM_EXPANSIONS: list[tuple[tuple[str, ...], str]] = [
    (
        ("connection pool", "db pool", "hikari", "jdbc", "pgbouncer", "checkout latency"),
        "HikariCP connection pool exhaustion SQLTransientConnectionException idle-in-transaction checkout",
    ),
    (
        ("cpu", "throttl", "cfs", "saturated"),
        "CPU saturation CFS quota throttling pod CPU limits horizontal scaling",
    ),
    (
        ("oom", "oomkilled", "memory leak", "heap", "137", "gc pause"),
        "OutOfMemoryError Java heap space exit code 137 OOMKilled memory leak",
    ),
    (
        ("cache", "redis", "valkey", "miss storm", "stampede", "evict"),
        "Redis cache miss storm stampede evicted_keys singleflight TTL jitter",
    ),
    (
        ("504", "psp", "payment gateway", "paymentunreachable", "paymentfailure", "readtimeout"),
        "external payment gateway 504 ReadTimeout circuit breaker PSP failover",
    ),
    (
        ("queue", "kafka", "consumer lag", "rebalance", "backlog", "dlq"),
        "Kafka consumer lag CommitFailedError rebalance storm dead-letter queue backlog",
    ),
    (
        ("slow query", "table scan", "sequential scan", "unindexed", "querycanceled"),
        "PostgreSQL slow query sequential scan missing index statement timeout",
    ),
    (
        ("deploy", "release", "rollout", "canary", "regression", "v2."),
        "faulty deployment regression canary rollback ArgoCD AttributeError HTTP 500",
    ),
    (
        ("dns", "coredns", "nxdomain", "servfail", "gaierror", "name resolution"),
        "CoreDNS SERVFAIL NXDOMAIN socket.gaierror conntrack NodeLocal DNSCache",
    ),
    (
        ("disk", "enospc", "no space", "/var/log", "wal", "fsync"),
        "DiskPressure ENOSPC no space left on device logrotate WAL fsync",
    ),
    (
        ("packet loss", "retrans", "grpc", "unavailable", "az-", "jitter"),
        "cross-AZ network packet loss TCP RetransSegs gRPC UNAVAILABLE",
    ),
    (
        ("auth", "jwks", "jwt", "401", "signing key", "kid-"),
        "authentication failure JWKS signing key rotation JWTValidationError unknown kid",
    ),
]


def rewrite_query_deterministic(query: str) -> str:
    """Expand an incident query deterministically with SRE domain synonyms."""
    if not query or not query.strip():
        return ""
    lower = query.lower()
    expansions: list[str] = []
    for triggers, phrase in SRE_SYNONYM_EXPANSIONS:
        if any(t in lower for t in triggers):
            expansions.append(phrase)

    if not expansions:
        return query.strip()

    # Keep query compact and avoid duplicating already present tokens excessively
    existing_tokens = set(re.findall(r"[a-z0-9_]+", lower))
    extra_terms: list[str] = []
    for phrase in expansions[:2]:
        for tok in phrase.split():
            if tok.lower() not in existing_tokens and tok.lower() not in {t.lower() for t in extra_terms}:
                extra_terms.append(tok)
    if not extra_terms:
        return query.strip()
    return f"{query.strip()} {' '.join(extra_terms[:18])}"


def rewrite_query(query: str, llm_rewriter=None) -> tuple[str, str]:
    """Rewrite a retrieval query using optional LLM callback or deterministic SRE expansion.

    Returns ``(rewritten_query, method_name)``.
    """
    if not query or not query.strip():
        return "", "none"

    if llm_rewriter is not None:
        try:
            rewritten = str(llm_rewriter(query)).strip()
            if rewritten:
                return rewritten, "llm"
        except Exception:
            pass

    return rewrite_query_deterministic(query), "deterministic_sre_expansion"
