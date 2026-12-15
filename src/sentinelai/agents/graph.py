"""LangGraph StateGraph wiring the five SentinelAI specialist agent nodes."""

from __future__ import annotations

import time
from typing import Any

from langgraph.graph import END, START, StateGraph

from sentinelai.agents.investigator import run_investigation_node
from sentinelai.agents.knowledge import run_knowledge_node
from sentinelai.agents.safety_gate import run_safety_gate_node
from sentinelai.agents.synthesizer import run_synthesis_node
from sentinelai.agents.triage import run_triage_node
from sentinelai.config import Settings, get_settings
from sentinelai.schemas import InvestigationState, Severity, TelemetrySource


def build_sentinel_graph(
    settings: Settings | None = None,
    leave_one_out_eval: bool = False,
):
    """Compile the 5-node LangGraph StateGraph for incident RCA."""
    cfg = settings or get_settings()

    builder = StateGraph(InvestigationState)

    builder.add_node("triage_agent", run_triage_node)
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

    builder.add_edge(START, "triage_agent")
    builder.add_edge("triage_agent", "investigation_agent")
    builder.add_edge("investigation_agent", "knowledge_agent")
    builder.add_edge("knowledge_agent", "synthesis_agent")
    builder.add_edge("synthesis_agent", "safety_gate_agent")
    builder.add_edge("safety_gate_agent", END)

    return builder.compile()


def run_investigation(
    incident_description: str,
    incident_id: str | None = None,
    incident_title: str | None = None,
    requested_service: str | None = None,
    requested_severity: Severity | None = None,
    telemetry_source: TelemetrySource | None = None,
    settings: Settings | None = None,
    leave_one_out_eval: bool = False,
) -> dict[str, Any]:
    """Execute the full 5-node LangGraph investigation workflow and return final state."""
    if not incident_description or not incident_description.strip():
        raise ValueError("Please provide a non-empty incident description.")

    cfg = settings or get_settings()
    active_source: TelemetrySource = telemetry_source or cfg.telemetry_source  # type: ignore[assignment]
    t0 = time.perf_counter()

    graph = build_sentinel_graph(settings=cfg, leave_one_out_eval=leave_one_out_eval)
    initial_state: InvestigationState = {
        "incident_id": incident_id or "",
        "incident_title": incident_title or "",
        "incident_description": incident_description.strip(),
        "requested_service": requested_service,
        "requested_severity": requested_severity,
        "telemetry_source": active_source,
        "mode": cfg.mode,
        "node_trace": [],
        "errors": [],
    }

    final_state = graph.invoke(initial_state)
    final_state["total_latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return dict(final_state)
