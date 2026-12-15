"""Unit tests for the 5-node LangGraph workflow and human approval persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from sentinelai.agents.graph import run_investigation
from sentinelai.agents.safety_gate import load_approval_history, record_approval_decision
from sentinelai.config import Settings
from sentinelai.data.generators import generate_all_datasets
from sentinelai.rag.vector_store import close_local_qdrant_clients


def _make_settings(tmp_path: Path) -> Settings:
    cfg = Settings(
        qdrant_path=tmp_path / "qdrant",
        data_dir=tmp_path / "data",
        demo_data_dir=tmp_path / "data" / "demo",
        knowledge_dir=tmp_path / "data" / "knowledge",
        artifacts_dir=tmp_path / "artifacts",
        approvals_file=tmp_path / "data" / "approvals.json",
        embedding_model="deterministic-hash",
    )
    cfg.ensure_directories()
    return cfg


def test_langgraph_executes_all_five_nodes_on_demo_incident(tmp_path: Path) -> None:
    try:
        cfg = _make_settings(tmp_path)
        generate_all_datasets(cfg)

        state = run_investigation(
            incident_description="Checkout service latency increased significantly at 14:05, with intermittent payment failures.",
            incident_id="INC-DEMO-001",
            settings=cfg,
        )

        node_names = [step["node"] for step in state["node_trace"]]
        assert node_names == [
            "triage_agent",
            "investigation_agent",
            "knowledge_agent",
            "synthesis_agent",
            "safety_gate_agent",
        ]

        assert state["triage"]["affected_service"] == "checkout-service"
        assert len(state["hypotheses"]) == 3
        assert state["hypotheses"][0]["root_cause_key"] == "db_connection_pool_exhaustion"
        assert any(ref.startswith("LOG-") for ref in state["hypotheses"][0]["source_references"])
        assert any(ref.startswith("RUNBOOK-") or ref.startswith("INCIDENT-") for ref in state["hypotheses"][0]["source_references"])
        assert state["safety_gate"]["requires_human_approval"] is True
        assert state["safety_gate"]["approval_status"] == "PENDING"
    finally:
        close_local_qdrant_clients()


def test_empty_incident_description_rejected(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    with pytest.raises(ValueError):
        run_investigation(incident_description="   ", settings=cfg)


def test_approval_decision_persisted_as_simulated(tmp_path: Path) -> None:
    try:
        cfg = _make_settings(tmp_path)
        generate_all_datasets(cfg)
        state = run_investigation(
            incident_description="Checkout latency spike at 14:05",
            incident_id="INC-DEMO-001",
            settings=cfg,
        )

        record = record_approval_decision(
            investigation_state=state,
            decision="APPROVED",
            reviewer="sre-student",
            notes="Verified metrics and RUNBOOK-DB-001",
            settings=cfg,
        )
        assert record.simulated_only is True
        assert record.decision == "APPROVED"

        history = load_approval_history(cfg)
        assert len(history) == 1
        assert history[0].approval_id == record.approval_id
    finally:
        close_local_qdrant_clients()
