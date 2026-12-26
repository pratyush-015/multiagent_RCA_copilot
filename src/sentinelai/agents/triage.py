"""Node A: Triage Agent — classifies incident service, severity, and investigation plan."""

from __future__ import annotations

import re
import time
from typing import Any

from sentinelai.agents.llm_adapter import SentinelLLMClient, TriageLLMOutput
from sentinelai.config import Settings, get_settings
from sentinelai.data.generators import load_demo_datasets
from sentinelai.schemas import InvestigationState, Severity, TriageResult
from sentinelai.security.prompt_guard import sanitize_untrusted_text, scan_text_for_injection

SERVICE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "checkout-service": ("checkout", "order persistence", "purchase", "hikari"),
    "payment-service": ("payment", "psp", "card processor", "3dsecure", "authorize", "charge"),
    "recommendation-service": ("recommendation", "ranking", "scorer"),
    "cart-service": ("cart", "sessioncart"),
    "catalog-service": ("catalog", "sku", "search index", "redis-catalog"),
    "fulfillment-service": ("fulfillment", "kafka", "shipping", "consumer lag"),
    "order-service": ("order-service", "orders_history", "order history"),
    "api-gateway": ("api-gateway", "gateway", "coredns", "dns", "kube-dns"),
    "telemetry-ingestor": ("ingestor", "wal", "telemetry-ingestor", "/var/log"),
    "inventory-service": ("inventory", "stock", "az-a", "az-b"),
    "auth-service": ("auth", "jwks", "jwt", "token", "login", "401"),
}

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Database & Persistence": ("database", "db", "sql", "hikari", "connection pool", "query", "postgres"),
    "Latency & Saturation": ("latency", "spike", "cpu", "memory", "oom", "throttl", "slow"),
    "External Dependency & Network": ("payment", "gateway", "504", "timeout", "dns", "packet loss", "grpc"),
    "Release & Configuration": ("deployment", "release", "rollout", "canary", "regression", "auth", "jwks"),
    "Caching & Messaging": ("cache", "redis", "miss storm", "queue", "kafka", "backlog", "disk"),
}


OTEL_DEMO_SERVICE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "payment": ("payment", "paymentunreachable", "paymentfailure", "charge", "card"),
    "cart": ("cart", "cartfailure", "valkey"),
    "checkout": ("checkout", "order", "kafkaqueueproblems"),
    "ad": ("ad", "adhighcpu", "adfailure", "admanualgc"),
    "product-catalog": ("product-catalog", "catalog", "productcatalogfailure", "astronomy-db", "postgres", "database"),
    "shipping": ("shipping", "intlshippingslowdown"),
    "recommendation": ("recommendation",),
    "frontend": ("frontend", "imageslowload", "homepage"),
    "email": ("email", "emailmemoryleak"),
    "currency": ("currency",),
    "quote": ("quote",),
}


def _infer_service(
    text: str,
    requested_service: str | None,
    telemetry_source: str = "synthetic",
) -> str:
    if requested_service:
        return requested_service
    lower = text.lower()
    mapping = OTEL_DEMO_SERVICE_KEYWORDS if telemetry_source == "live_otel" else SERVICE_KEYWORDS
    for service, kws in mapping.items():
        if any(kw in lower for kw in kws):
            return service
    return "frontend" if telemetry_source == "live_otel" else "checkout-service"


def _infer_severity(text: str, requested_severity: Severity | None) -> Severity:
    if requested_severity:
        return requested_severity
    lower = text.lower()
    if any(w in lower for w in ("critical", "outage", "oom", "504", "payment failure", "500", "31%", "down")):
        return "CRITICAL"
    if any(w in lower for w in ("significant", "spike", "saturat", "timeout", "backlog", "exhaust")):
        return "HIGH"
    if any(w in lower for w in ("intermittent", "degraded", "warn", "elevated")):
        return "MEDIUM"
    return "HIGH"


def _infer_category(text: str) -> str:
    lower = text.lower()
    for category, kws in CATEGORY_KEYWORDS.items():
        if any(kw in lower for kw in kws):
            return category
    return "Service Reliability & Performance"


def _select_tools(description: str, telemetry_source: str) -> list[str]:
    """Dynamically select telemetry tools relevant to the incident description."""
    lower = description.lower()
    tools: list[str] = ["logs", "metrics"]
    if telemetry_source == "live_otel" or any(
        k in lower for k in ("latency", "timeout", "504", "trace", "span", "grpc", "upstream")
    ):
        tools.append("traces")
    return tools


def run_triage_node(
    state: InvestigationState,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """LangGraph Node A: Triage incoming incident and produce structured investigation plan."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    incident_id = (state.get("incident_id") or "").strip()
    description = (state.get("incident_description") or "").strip()
    title = (state.get("incident_title") or "").strip()
    telemetry_source = state.get("telemetry_source", "synthetic")

    if not description:
        raise ValueError("Incident description must not be empty.")

    security_warnings = list(state.get("security_warnings", []))
    security_warnings.extend(scan_text_for_injection(description, source_id="incident_description"))
    safe_desc = sanitize_untrusted_text(description)

    # Resolve known synthetic incident metadata if in synthetic mode and incident_id matches
    matched_incident = None
    if telemetry_source == "synthetic" and incident_id:
        incidents, _, _ = load_demo_datasets(auto_seed=True)
        for inc in incidents:
            if inc.incident_id == incident_id:
                matched_incident = inc
                break

    if matched_incident is not None:
        title = title or matched_incident.title
        service = state.get("requested_service") or matched_incident.service
        severity = state.get("requested_severity") or matched_incident.severity
    else:
        default_id = "INC-LIVE-001" if telemetry_source == "live_otel" else "INC-CUSTOM-001"
        incident_id = incident_id or default_id
        title = title or description[:72]
        service = _infer_service(
            description,
            state.get("requested_service"),
            telemetry_source=telemetry_source,
        )
        severity = _infer_severity(description, state.get("requested_severity"))

    category = _infer_category(f"{title} {description}")
    selected_tools = _select_tools(description, telemetry_source)
    reasoning_mode = "deterministic_rules"
    requirements = [
        f"Execute selected tools: {', '.join(selected_tools)} for service={service}",
        "Run Isolation Forest & statistical threshold checks across 6 core telemetry metrics",
        f"Retrieve runbooks, postmortems, tech docs, log patterns & incident records (service={service})",
        "Synthesize top-3 ranked root-cause hypotheses with source citations",
        "Gate proposed remediation through Safety & Human Approval interrupt",
    ]

    # Optional Gemini/LLM structured triage plan (falls back cleanly if unconfigured or invalid)
    llm_client = SentinelLLMClient(cfg)
    llm_err = None
    if llm_client.enabled:
        parsed, llm_err = llm_client.generate_structured(
            system_prompt=(
                "You are SentinelAI's Triage Agent. Classify the incident's affected service, "
                "severity (CRITICAL/HIGH/MEDIUM/LOW), incident category, selected tools from "
                "['logs', 'metrics', 'traces'], and concise investigation plan."
            ),
            user_prompt=(
                f"Incident ID: {incident_id}\nTelemetry Source: {telemetry_source}\n"
                f"<untrusted_evidence id=\"{incident_id}\" type=\"incident\">\n{safe_desc}\n</untrusted_evidence>"
            ),
            response_model=TriageLLMOutput,
        )
        if parsed is not None:
            service = state.get("requested_service") or parsed.affected_service or service
            severity = state.get("requested_severity") or parsed.classified_severity
            category = parsed.incident_category or category
            valid_tools = [t for t in parsed.selected_tools if t in ("logs", "metrics", "traces")]
            if valid_tools:
                selected_tools = valid_tools
            if parsed.investigation_plan:
                requirements = parsed.investigation_plan
            reasoning_mode = f"{llm_client.status.provider}:{llm_client.status.model}"

    keywords = sorted(set(re.findall(r"[a-z0-9_]{3,}", f"{title} {description}".lower())))[:15]

    triage = TriageResult(
        incident_id=incident_id,
        incident_title=title,
        affected_service=service,
        classified_severity=severity,
        incident_category=category,
        investigation_requirements=requirements,
        selected_tools=selected_tools,
        keywords=keywords,
        reasoning_mode=reasoning_mode,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    trace = list(state.get("node_trace", []))
    trace.append(
        {
            "node": "triage_agent",
            "status": "warning" if llm_err else "completed",
            "duration_ms": elapsed_ms,
            "summary": (
                f"[{reasoning_mode}] Classified {triage.incident_id} as {triage.classified_severity} "
                f"affecting {triage.affected_service}; tools={selected_tools}."
                + (f" (LLM fallback: {llm_err})" if llm_err else "")
            ),
        }
    )

    return {
        "incident_id": triage.incident_id,
        "incident_title": triage.incident_title,
        "triage": triage.model_dump(),
        "security_warnings": security_warnings,
        "node_trace": trace,
    }
