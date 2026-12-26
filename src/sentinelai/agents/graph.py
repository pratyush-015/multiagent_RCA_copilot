"""LangGraph StateGraph with conditional routing, checkpointing, and human-approval interrupts."""

from __future__ import annotations

import time
import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from sentinelai.agents.investigator import run_investigation_node
from sentinelai.agents.knowledge import run_knowledge_node
from sentinelai.agents.persistence import (
    append_conversation_turn,
    get_memory_checkpointer,
    save_investigation_snapshot,
)
from sentinelai.agents.safety_gate import record_approval_decision, run_safety_gate_node
from sentinelai.agents.synthesizer import run_synthesis_node
from sentinelai.agents.triage import run_triage_node
from sentinelai.config import Settings, get_settings
from sentinelai.schemas import InvestigationState, Severity, TelemetrySource


def _route_after_investigation(state: InvestigationState) -> str:
    """Retry investigation once with broadened scope if zero telemetry was collected."""
    inv = state.get("investigation") or {}
    attempts = int(state.get("investigation_attempts", 1))
    has_signals = bool(
        inv.get("matched_logs")
        or inv.get("trace_spans")
        or (inv.get("anomaly_summary") or {}).get("total_points", 0) > 0
    )
    if not has_signals and attempts < 2 and state.get("telemetry_source") == "live_otel":
        return "investigation_agent"
    return "knowledge_agent"


def _route_after_knowledge(state: InvestigationState) -> str:
    """Retry retrieval once with relaxed metadata filters if fewer than 2 docs matched."""
    docs = state.get("retrieved_docs") or []
    attempts = int(state.get("retrieval_attempts", 1))
    if len(docs) < 2 and attempts < 2:
        return "knowledge_agent"
    return "synthesis_agent"


def _route_after_safety_gate(state: InvestigationState) -> str:
    """Pause at human_approval interrupt node when interactive interrupts are enabled."""
    if state.get("enable_interrupt", False):
        return "human_approval_node"
    return END


def _build_human_approval_node(settings: Settings):
    def human_approval_node(state: InvestigationState) -> dict[str, Any]:
        gate = dict(state.get("safety_gate") or {})
        top1 = (state.get("hypotheses") or [{}])[0]
        payload = interrupt(
            {
                "incident_id": state.get("incident_id"),
                "top_hypothesis": top1.get("root_cause_label", "Unknown"),
                "risk_level": gate.get("risk_level", "MEDIUM"),
                "confidence": top1.get("confidence", 0.0),
                "proposed_remediation": gate.get("proposed_remediation", []),
                "security_warnings": state.get("security_warnings", []),
                "message": "Explicit human approval required before remediation is marked APPROVED.",
            }
        )
        decision = str((payload or {}).get("decision", "REJECTED")).upper()
        if decision not in ("APPROVED", "REJECTED"):
            decision = "REJECTED"
        reviewer = str((payload or {}).get("reviewer", "oncall-sre"))
        notes = str((payload or {}).get("notes", ""))

        rec = record_approval_decision(
            investigation_state=state,
            decision=decision,  # type: ignore[arg-type]
            reviewer=reviewer,
            notes=notes,
            settings=settings,
        )
        gate["approval_status"] = decision
        trace = list(state.get("node_trace", []))
        trace.append(
            {
                "node": "human_approval_node",
                "status": "completed" if decision == "APPROVED" else "warning",
                "duration_ms": 0.0,
                "summary": f"Resumed interrupt: {decision} by {reviewer} ({rec.approval_id}).",
            }
        )
        return {
            "safety_gate": gate,
            "human_decision": rec.model_dump(),
            "node_trace": trace,
        }

    return human_approval_node


def build_sentinel_graph(
    settings: Settings | None = None,
    leave_one_out_eval: bool = False,
    checkpointer=None,
):
    """Compile the multi-agent LangGraph StateGraph with conditional routing & checkpointing."""
    cfg = settings or get_settings()

    builder = StateGraph(InvestigationState)

    builder.add_node("triage_agent", lambda state: run_triage_node(state, settings=cfg))
    builder.add_node(
        "investigation_agent",
        lambda state: run_investigation_node(
            state, settings=cfg, leave_one_out_eval=leave_one_out_eval
        ),
    )
    builder.add_node(
        "knowledge_agent",
        lambda state: run_knowledge_node(state, settings=cfg),
    )
    builder.add_node(
        "synthesis_agent",
        lambda state: run_synthesis_node(state, settings=cfg),
    )
    builder.add_node(
        "safety_gate_agent",
        lambda state: run_safety_gate_node(state, settings=cfg),
    )
    builder.add_node("human_approval_node", _build_human_approval_node(cfg))

    builder.add_edge(START, "triage_agent")
    builder.add_edge("triage_agent", "investigation_agent")
    builder.add_conditional_edges(
        "investigation_agent",
        _route_after_investigation,
        {
            "investigation_agent": "investigation_agent",
            "knowledge_agent": "knowledge_agent",
        },
    )
    builder.add_conditional_edges(
        "knowledge_agent",
        _route_after_knowledge,
        {
            "knowledge_agent": "knowledge_agent",
            "synthesis_agent": "synthesis_agent",
        },
    )
    builder.add_edge("synthesis_agent", "safety_gate_agent")
    builder.add_conditional_edges(
        "safety_gate_agent",
        _route_after_safety_gate,
        {
            "human_approval_node": "human_approval_node",
            END: END,
        },
    )
    builder.add_edge("human_approval_node", END)

    return builder.compile(checkpointer=checkpointer)


def run_investigation(
    incident_description: str,
    incident_id: str | None = None,
    incident_title: str | None = None,
    requested_service: str | None = None,
    requested_severity: Severity | None = None,
    telemetry_source: TelemetrySource | None = None,
    incident_type_filter: str | None = None,
    date_from_filter: str | None = None,
    date_to_filter: str | None = None,
    settings: Settings | None = None,
    leave_one_out_eval: bool = False,
    enable_interrupt: bool = False,
    thread_id: str | None = None,
    persist_history: bool = True,
) -> dict[str, Any]:
    """Execute the LangGraph workflow with checkpointing and optional approval interrupt."""
    if not incident_description or not incident_description.strip():
        raise ValueError("Please provide a non-empty incident description.")

    cfg = settings or get_settings()
    active_source: TelemetrySource = telemetry_source or cfg.telemetry_source  # type: ignore[assignment]
    active_thread_id = thread_id or f"thread-{uuid.uuid4().hex[:10]}"
    t0 = time.perf_counter()

    checkpointer = get_memory_checkpointer(cfg) if (enable_interrupt or persist_history) else None
    graph = build_sentinel_graph(
        settings=cfg,
        leave_one_out_eval=leave_one_out_eval,
        checkpointer=checkpointer,
    )

    initial_state: InvestigationState = {
        "thread_id": active_thread_id,
        "incident_id": incident_id or "",
        "incident_title": incident_title or "",
        "incident_description": incident_description.strip(),
        "requested_service": requested_service,
        "requested_severity": requested_severity,
        "incident_type_filter": incident_type_filter,
        "date_from_filter": date_from_filter,
        "date_to_filter": date_to_filter,
        "telemetry_source": active_source,
        "mode": cfg.mode,
        "enable_interrupt": enable_interrupt,
        "investigation_attempts": 0,
        "retrieval_attempts": 0,
        "security_warnings": [],
        "node_trace": [],
        "errors": [],
    }

    run_config = {"configurable": {"thread_id": active_thread_id}} if checkpointer is not None else None
    raw_state = (
        graph.invoke(initial_state, config=run_config)
        if run_config is not None
        else graph.invoke(initial_state)
    )
    final_state = dict(raw_state)
    final_state["thread_id"] = active_thread_id
    final_state["total_latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    is_interrupted = bool("__interrupt__" in final_state and final_state["__interrupt__"])
    if run_config is not None:
        snapshot = graph.get_state(run_config)
        if snapshot is not None:
            task_interrupts = [
                str(intr.value)
                for task in (snapshot.tasks or ())
                for intr in (getattr(task, "interrupts", ()) or ())
            ]
            if snapshot.next or task_interrupts:
                is_interrupted = True
                final_state["__interrupt__"] = task_interrupts
    status = "paused_awaiting_approval" if is_interrupted else "completed"
    final_state["_checkpoint_status"] = status
    if "__interrupt__" in final_state:
        final_state["__interrupt__"] = [str(x) for x in final_state["__interrupt__"]]

    if persist_history and not leave_one_out_eval:
        save_investigation_snapshot(
            thread_id=active_thread_id,
            state=final_state,
            checkpoint_status=status,
            settings=cfg,
        )
        append_conversation_turn(
            thread_id=active_thread_id,
            role="user",
            content=incident_description.strip(),
            settings=cfg,
        )
        append_conversation_turn(
            thread_id=active_thread_id,
            role="assistant",
            content=str(final_state.get("synthesis_summary", "Investigation completed.")),
            settings=cfg,
        )

    return final_state


def resume_investigation(
    thread_id: str,
    decision: str,
    reviewer: str = "oncall-sre",
    notes: str = "",
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Resume a paused LangGraph checkpoint thread with an explicit human approval decision."""
    cfg = settings or get_settings()
    checkpointer = get_memory_checkpointer(cfg)
    graph = build_sentinel_graph(settings=cfg, checkpointer=checkpointer)
    run_config = {"configurable": {"thread_id": thread_id}}

    resumed = dict(
        graph.invoke(
            Command(
                resume={
                    "decision": decision.upper(),
                    "reviewer": reviewer,
                    "notes": notes,
                }
            ),
            config=run_config,
        )
    )
    resumed["thread_id"] = thread_id
    resumed["_checkpoint_status"] = "completed"
    save_investigation_snapshot(
        thread_id=thread_id,
        state=resumed,
        checkpoint_status="completed",
        settings=cfg,
    )
    append_conversation_turn(
        thread_id=thread_id,
        role="human_approval",
        content=f"{decision.upper()} by {reviewer}: {notes}".strip(),
        settings=cfg,
    )
    return resumed
