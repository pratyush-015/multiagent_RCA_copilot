"""Structured Pydantic schemas and LangGraph shared state for SentinelAI."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

Severity = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
DocType = Literal[
    "runbook",
    "historical_incident",
    "technical_doc",
    "log_pattern",
    "incident_record",
]
RiskLevel = Literal["LOW", "HIGH", "MEDIUM"]
ApprovalDecision = Literal["PENDING", "APPROVED", "REJECTED"]
TelemetrySource = Literal["synthetic", "live_otel"]

ROOT_CAUSE_CATALOG: dict[str, str] = {
    "db_connection_pool_exhaustion": "Database connection pool exhaustion",
    "cpu_saturation": "CPU saturation",
    "memory_leak": "Memory leak",
    "cache_miss_storm": "Cache failure or cache miss storm",
    "payment_gateway_timeout": "Payment gateway timeout",
    "queue_backlog": "Queue backlog",
    "slow_database_queries": "Slow database queries",
    "faulty_deployment": "Faulty software deployment",
    "dns_resolution_failure": "DNS resolution failure",
    "disk_pressure": "Disk pressure",
    "network_packet_loss": "Network packet loss",
    "auth_service_failure": "Authentication service failure",
}

METRIC_COLUMNS: list[str] = [
    "cpu_utilization",
    "memory_utilization",
    "request_latency_ms",
    "http_error_rate",
    "db_connection_utilization",
    "queue_length",
]


class IncidentRecord(BaseModel):
    """Synthetic or live incident record."""

    incident_id: str
    title: str
    description: str
    service: str
    severity: Severity
    started_at: str
    ground_truth_root_cause: str | None = None
    ground_truth_label: str | None = None
    expected_doc_ids: list[str] = Field(default_factory=list)
    is_synthetic: bool = True
    telemetry_source: TelemetrySource = "synthetic"


class LogEntry(BaseModel):
    """Structured application log entry (synthetic or live OTel)."""

    log_id: str
    incident_id: str
    timestamp: str
    service: str
    level: Literal["INFO", "WARN", "ERROR", "FATAL"]
    message: str
    stack_trace: str | None = None
    error_code: str | None = None
    trace_id: str | None = None
    span_id: str | None = None
    telemetry_source: TelemetrySource = "synthetic"


class MetricPoint(BaseModel):
    """Single time-series observation for core service metrics."""

    metric_id: str
    incident_id: str
    timestamp: str
    service: str
    cpu_utilization: float
    memory_utilization: float
    request_latency_ms: float
    http_error_rate: float
    db_connection_utilization: float
    queue_length: float
    is_anomalous_ground_truth: bool = False
    telemetry_source: TelemetrySource = "synthetic"


class TraceSpan(BaseModel):
    """OpenTelemetry distributed trace span."""

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    service: str
    operation: str
    start_time: str
    duration_ms: float
    status_code: str = "OK"
    error: bool = False
    attributes: dict[str, Any] = Field(default_factory=dict)
    telemetry_source: TelemetrySource = "live_otel"


class CorrelatedLogTrace(BaseModel):
    """Trace-to-log correlation record linking spans and logs."""

    trace_id: str
    span_id: str | None = None
    service: str
    correlation_method: Literal["trace_id_exact", "time_window_service"]
    log_ids: list[str] = Field(default_factory=list)
    span_operations: list[str] = Field(default_factory=list)
    error_messages: list[str] = Field(default_factory=list)


class TimelineEvent(BaseModel):
    """Unified chronological event across metrics, logs, traces, and faults."""

    timestamp: str
    phase: str
    event_type: Literal["baseline", "metric", "log", "trace", "fault"]
    service: str
    severity: str = "INFO"
    ref_id: str = ""
    trace_id: str | None = None
    summary: str
    telemetry_source: TelemetrySource = "synthetic"


class ServicePerformanceSummary(BaseModel):
    """Per-service golden-signal performance summary."""

    service: str
    request_count: int = 0
    error_rate_pct: float = 0.0
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    cpu_utilization: float | None = None
    memory_utilization: float | None = None
    telemetry_source: TelemetrySource = "live_otel"


class FaultInjectionRecord(BaseModel):
    """Record of a fault injection scenario triggered against the demo stack."""

    fault_id: str
    scenario_key: str
    category: Literal["cpu", "latency", "database", "service_failure", "queue", "memory"]
    target_service: str
    description: str
    mechanism: str
    triggered_at: str
    active: bool = True


class KnowledgeDocument(BaseModel):
    """Knowledge document stored in the RAG knowledge base (runbooks, postmortems, docs, logs, incidents)."""

    doc_id: str
    doc_type: DocType
    title: str
    service: str
    severity: Severity
    incident_type: str = "general"
    doc_date: str = "2026-10-01"
    root_cause_key: str
    source: str
    content: str
    remediation_steps: list[str] = Field(default_factory=list)
    risk_level: Literal["LOW", "MEDIUM", "HIGH"] = "MEDIUM"
    is_synthetic: bool = True


class RetrievedChunk(BaseModel):
    """Retrieved document chunk with hybrid scoring, reranking, and source attribution."""

    chunk_id: str
    doc_id: str
    doc_type: DocType
    title: str
    service: str
    severity: Severity
    incident_type: str = "general"
    doc_date: str = "2026-10-01"
    source: str
    text: str
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float | None = None
    reranker_backend: str = "none"
    bm25_rank: int | None = None
    dense_rank: int | None = None


class TriageResult(BaseModel):
    """Output of the Triage Agent node."""

    incident_id: str
    incident_title: str
    affected_service: str
    classified_severity: Severity
    incident_category: str
    investigation_requirements: list[str]
    selected_tools: list[str] = Field(default_factory=lambda: ["logs", "metrics", "traces"])
    keywords: list[str]
    reasoning_mode: str = "deterministic_rules"


class AnomalySummary(BaseModel):
    """Output of ML Isolation Forest and statistical threshold analysis."""

    model_config = ConfigDict(protected_namespaces=())

    total_points: int
    anomalous_points: int
    anomaly_ratio: float
    model_name: str = "IsolationForest"
    threshold_breaches: dict[str, int] = Field(default_factory=dict)
    peak_metrics: dict[str, float] = Field(default_factory=dict)
    mean_baseline: dict[str, float] = Field(default_factory=dict)
    mean_incident: dict[str, float] = Field(default_factory=dict)
    anomalous_timestamps: list[str] = Field(default_factory=list)
    metric_ref_ids: list[str] = Field(default_factory=list)


class InvestigationEvidence(BaseModel):
    """Structured output of the Investigation Agent node."""

    telemetry_source: TelemetrySource = "synthetic"
    matched_logs: list[LogEntry] = Field(default_factory=list)
    error_patterns: list[str] = Field(default_factory=list)
    stack_traces: list[str] = Field(default_factory=list)
    anomaly_summary: AnomalySummary
    ml_predicted_root_cause: str | None = None
    ml_class_probabilities: dict[str, float] = Field(default_factory=dict)
    log_ref_ids: list[str] = Field(default_factory=list)
    metric_ref_ids: list[str] = Field(default_factory=list)
    trace_spans: list[TraceSpan] = Field(default_factory=list)
    correlated_traces: list[CorrelatedLogTrace] = Field(default_factory=list)
    timeline_events: list[TimelineEvent] = Field(default_factory=list)
    service_performance: list[ServicePerformanceSummary] = Field(default_factory=list)
    investigation_notes: list[str] = Field(default_factory=list)


class RootCauseHypothesis(BaseModel):
    """Ranked root-cause hypothesis with evidence and citations."""

    rank: int
    root_cause_key: str
    root_cause_label: str
    confidence: float = Field(ge=0.0, le=1.0)
    diagnosis_source: Literal[
        "ml_feature_classifier",
        "hybrid_ml_and_rules",
        "deterministic_rules",
        "llm",
    ]
    supporting_evidence: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    source_references: list[str] = Field(default_factory=list)
    explanation: str
    recommended_fix: list[str] = Field(default_factory=list)


class SafetyGateResult(BaseModel):
    """Output of the Safety and Human Approval Agent node."""

    sufficient_evidence: bool
    confidence_flag: Literal["OK", "LOW_CONFIDENCE", "CONTRADICTORY"]
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    requires_human_approval: bool = True
    approval_status: ApprovalDecision = "PENDING"
    safety_checks: list[str] = Field(default_factory=list)
    proposed_remediation: list[str] = Field(default_factory=list)
    audit_note: str = ""


class ApprovalRecord(BaseModel):
    """Persisted simulated human approval decision."""

    approval_id: str
    incident_id: str
    incident_title: str
    top_hypothesis: str
    confidence: float
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    recommended_remediation: list[str]
    decision: ApprovalDecision
    reviewer: str
    notes: str
    decided_at: str
    simulated_only: bool = True


class NodeTraceEntry(BaseModel):
    """Execution trace entry for a LangGraph node."""

    node: str
    status: Literal["completed", "warning", "failed"]
    duration_ms: float
    summary: str


class InvestigationState(TypedDict, total=False):
    """Shared LangGraph state passed across all five specialist agent nodes."""

    # Inputs
    thread_id: str
    incident_id: str
    incident_title: str
    incident_description: str
    requested_service: str | None
    requested_severity: Severity | None
    incident_type_filter: str | None
    date_from_filter: str | None
    date_to_filter: str | None
    telemetry_source: TelemetrySource
    mode: str
    enable_interrupt: bool

    # Node A: Triage Agent
    triage: dict[str, Any]

    # Node B: Investigation Agent
    investigation: dict[str, Any]
    investigation_attempts: int

    # Node C: Knowledge Agent
    retrieved_docs: list[dict[str, Any]]
    retrieval_metadata: dict[str, Any]
    retrieval_attempts: int

    # Node D: RCA Synthesis Agent
    hypotheses: list[dict[str, Any]]
    synthesis_summary: str

    # Node E: Safety and Human Approval Agent
    safety_gate: dict[str, Any]
    human_decision: dict[str, Any]

    # Security & Execution metadata
    security_warnings: list[str]
    conversation_history: list[dict[str, str]]
    node_trace: list[dict[str, Any]]
    total_latency_ms: float
    errors: list[str]
