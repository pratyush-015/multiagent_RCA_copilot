"""Node E: Safety and Human Approval Agent — validates evidence & persists approval audit log."""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from sentinelai.config import Settings, get_settings
from sentinelai.data.generators import load_knowledge_documents
from sentinelai.schemas import (
    ApprovalDecision,
    ApprovalRecord,
    InvestigationState,
    RiskLevel,
    SafetyGateResult,
)


def _infer_risk_level(top_rc_key: str, severity: str, settings: Settings) -> RiskLevel:
    docs = load_knowledge_documents(settings, auto_seed=True)
    for doc in docs:
        if doc.doc_type == "runbook" and doc.root_cause_key == top_rc_key:
            return doc.risk_level  # type: ignore[return-value]
    return "HIGH" if severity == "CRITICAL" else "MEDIUM"


def run_safety_gate_node(
    state: InvestigationState,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """LangGraph Node E: Check evidence sufficiency, flag uncertainty, require human approval."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()

    triage = state["triage"]
    investigation = state["investigation"]
    hypotheses = state.get("hypotheses", [])
    retrieved_docs = state.get("retrieved_docs", [])
    security_warnings = list(state.get("security_warnings", []))

    anomaly = investigation.get("anomaly_summary", {})
    has_logs = len(investigation.get("matched_logs", [])) > 0
    has_metrics = anomaly.get("total_points", 0) > 0
    has_spans = len(investigation.get("trace_spans", [])) > 0
    has_knowledge = len(retrieved_docs) > 0
    source = investigation.get("telemetry_source", "synthetic")

    sufficient_evidence = (has_logs or has_metrics or has_spans) and has_knowledge
    checks: list[str] = [
        (
            f"Telemetry check ({source}): logs={'present' if has_logs else 'missing'}, "
            f"metrics={'present' if has_metrics else 'missing'}, "
            f"traces={'present' if has_spans else 'none'}."
        ),
        f"Knowledge retrieval check: {len(retrieved_docs)} supporting RAG documents retrieved.",
    ]
    if security_warnings:
        checks.append(
            f"SECURITY ALERT: {len(security_warnings)} prompt-injection pattern(s) neutralized in untrusted evidence."
        )

    if not hypotheses:
        gate = SafetyGateResult(
            sufficient_evidence=False,
            confidence_flag="LOW_CONFIDENCE",
            risk_level="HIGH",
            requires_human_approval=True,
            approval_status="PENDING",
            safety_checks=checks + ["No hypotheses generated; escalating to manual triage."],
            proposed_remediation=[],
            audit_note="No automated execution performed. Manual operator intervention required.",
        )
    else:
        top1 = hypotheses[0]
        top2 = hypotheses[1] if len(hypotheses) > 1 else None
        top_conf = float(top1.get("confidence", 0.0))
        ml_top = investigation.get("ml_predicted_root_cause")
        ml_probs = investigation.get("ml_class_probabilities", {})
        ml_top_prob = float(ml_probs.get(ml_top, 0.0)) if ml_top else 0.0

        contradictory = bool(
            (ml_top and ml_top != top1["root_cause_key"] and ml_top_prob >= 0.40)
            or (top2 and abs(top_conf - float(top2.get("confidence", 0.0))) < 0.05)
        )

        if not sufficient_evidence or top_conf < 0.45:
            flag = "LOW_CONFIDENCE"
            checks.append(
                f"Low confidence flag raised (confidence={top_conf:.2f}, sufficient_evidence={sufficient_evidence})."
            )
        elif contradictory:
            flag = "CONTRADICTORY"
            checks.append(
                f"Contradictory signal flag: ML model top={ml_top} ({ml_top_prob:.2f}) vs "
                f"synthesized top={top1['root_cause_key']} ({top_conf:.2f})."
            )
        else:
            flag = "OK"
            checks.append(
                f"Evidence and confidence checks passed (confidence={top_conf:.2f}, citations={len(top1.get('source_references', []))})."
            )

        risk_level = _infer_risk_level(
            top1["root_cause_key"], triage.get("classified_severity", "HIGH"), cfg
        )
        checks.append(
            f"Human-in-the-loop gate enforced (risk={risk_level}). No infrastructure actions executed."
        )

        gate = SafetyGateResult(
            sufficient_evidence=sufficient_evidence,
            confidence_flag=flag,
            risk_level=risk_level,
            requires_human_approval=True,
            approval_status="PENDING",
            safety_checks=checks,
            proposed_remediation=list(top1.get("recommended_fix", [])),
            audit_note=(
                "Awaiting explicit human approval. Approval is simulated and logged locally; "
                "no shell commands or production changes are executed."
            ),
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    trace = list(state.get("node_trace", []))
    trace.append(
        {
            "node": "safety_gate_agent",
            "status": "completed" if gate.confidence_flag == "OK" else "warning",
            "duration_ms": elapsed_ms,
            "summary": (
                f"Safety gate status={gate.confidence_flag}, risk={gate.risk_level}, "
                f"approval={gate.approval_status}."
            ),
        }
    )

    total_latency_ms = round(sum(float(entry.get("duration_ms", 0.0)) for entry in trace), 2)

    return {
        "safety_gate": gate.model_dump(),
        "node_trace": trace,
        "total_latency_ms": total_latency_ms,
    }


def load_approval_history(settings: Settings | None = None) -> list[ApprovalRecord]:
    """Load persisted simulated human approval records from disk."""
    cfg = settings or get_settings()
    if not cfg.approvals_file.exists():
        return []
    raw = json.loads(cfg.approvals_file.read_text(encoding="utf-8"))
    return [ApprovalRecord(**item) for item in raw]


def record_approval_decision(
    investigation_state: InvestigationState,
    decision: ApprovalDecision,
    reviewer: str = "oncall-engineer",
    notes: str = "",
    settings: Settings | None = None,
) -> ApprovalRecord:
    """Persist an explicit human approval or rejection decision (simulated only)."""
    if decision not in ("APPROVED", "REJECTED"):
        raise ValueError("Human decision must be 'APPROVED' or 'REJECTED'.")

    cfg = settings or get_settings()
    cfg.ensure_directories()

    hypotheses = investigation_state.get("hypotheses", [])
    top1 = hypotheses[0] if hypotheses else {}
    gate = investigation_state.get("safety_gate", {})

    record = ApprovalRecord(
        approval_id=f"APR-{uuid.uuid4().hex[:8].upper()}",
        incident_id=investigation_state.get("incident_id", "UNKNOWN"),
        incident_title=investigation_state.get("incident_title", "Untitled Incident"),
        top_hypothesis=top1.get("root_cause_label", "Unknown"),
        confidence=float(top1.get("confidence", 0.0)),
        risk_level=gate.get("risk_level", "MEDIUM"),
        recommended_remediation=list(gate.get("proposed_remediation", [])),
        decision=decision,
        reviewer=reviewer.strip() or "oncall-engineer",
        notes=notes.strip(),
        decided_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        simulated_only=True,
    )

    history = load_approval_history(cfg)
    history.insert(0, record)
    cfg.approvals_file.write_text(
        json.dumps([r.model_dump() for r in history], indent=2),
        encoding="utf-8",
    )
    return record
