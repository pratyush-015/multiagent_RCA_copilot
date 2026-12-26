"""Persistent SQLite storage for LangGraph investigation state, checkpoints, and history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from sentinelai.config import Settings, get_settings

_CHECKPOINTER_CACHE: dict[str, MemorySaver] = {}


def get_memory_checkpointer(settings: Settings | None = None) -> MemorySaver:
    """Return a cached LangGraph MemorySaver keyed by state_db_path."""
    cfg = settings or get_settings()
    key = str(cfg.state_db_path.resolve())
    if key not in _CHECKPOINTER_CACHE:
        _CHECKPOINTER_CACHE[key] = MemorySaver()
    return _CHECKPOINTER_CACHE[key]


def _connect(settings: Settings) -> sqlite3.Connection:
    settings.ensure_directories()
    conn = sqlite3.connect(str(settings.state_db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS investigations (
            thread_id TEXT PRIMARY KEY,
            incident_id TEXT NOT NULL,
            incident_title TEXT NOT NULL,
            telemetry_source TEXT NOT NULL,
            service TEXT,
            severity TEXT,
            top_hypothesis TEXT,
            confidence REAL,
            approval_status TEXT,
            checkpoint_status TEXT NOT NULL,
            state_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS conversation_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def save_investigation_snapshot(
    thread_id: str,
    state: dict[str, Any],
    checkpoint_status: str = "completed",
    settings: Settings | None = None,
) -> None:
    """Persist the latest LangGraph investigation state snapshot to SQLite."""
    cfg = settings or get_settings()
    triage = state.get("triage") or {}
    hyps = state.get("hypotheses") or []
    top1 = hyps[0] if hyps else {}
    gate = state.get("safety_gate") or {}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    conn = _connect(cfg)
    try:
        conn.execute(
            """
            INSERT INTO investigations (
                thread_id, incident_id, incident_title, telemetry_source,
                service, severity, top_hypothesis, confidence,
                approval_status, checkpoint_status, state_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                incident_id=excluded.incident_id,
                incident_title=excluded.incident_title,
                telemetry_source=excluded.telemetry_source,
                service=excluded.service,
                severity=excluded.severity,
                top_hypothesis=excluded.top_hypothesis,
                confidence=excluded.confidence,
                approval_status=excluded.approval_status,
                checkpoint_status=excluded.checkpoint_status,
                state_json=excluded.state_json,
                updated_at=excluded.updated_at
            """,
            (
                thread_id,
                str(state.get("incident_id", "")),
                str(state.get("incident_title", "")),
                str(state.get("telemetry_source", "synthetic")),
                str(triage.get("affected_service", "")),
                str(triage.get("classified_severity", "")),
                str(top1.get("root_cause_label", "Unknown")),
                float(top1.get("confidence", 0.0)),
                str(gate.get("approval_status", "PENDING")),
                checkpoint_status,
                json.dumps(state, default=str),
                now,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def list_investigation_history(
    settings: Settings | None = None,
    limit: int = 30,
) -> list[dict[str, Any]]:
    """Return recent persisted investigation records ordered by most recently updated."""
    cfg = settings or get_settings()
    if not cfg.state_db_path.exists():
        return []
    conn = _connect(cfg)
    try:
        rows = conn.execute(
            """
            SELECT thread_id, incident_id, incident_title, telemetry_source,
                   service, severity, top_hypothesis, confidence,
                   approval_status, checkpoint_status, updated_at
            FROM investigations
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def load_investigation_by_thread(
    thread_id: str,
    settings: Settings | None = None,
) -> dict[str, Any] | None:
    """Load a full persisted investigation state by thread_id."""
    cfg = settings or get_settings()
    if not cfg.state_db_path.exists():
        return None
    conn = _connect(cfg)
    try:
        row = conn.execute(
            "SELECT state_json, checkpoint_status FROM investigations WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        if not row:
            return None
        state = json.loads(row["state_json"])
        state["_checkpoint_status"] = row["checkpoint_status"]
        return state
    finally:
        conn.close()


def append_conversation_turn(
    thread_id: str,
    role: str,
    content: str,
    settings: Settings | None = None,
) -> None:
    """Persist a conversation / investigation trace message in SQLite."""
    cfg = settings or get_settings()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    conn = _connect(cfg)
    try:
        conn.execute(
            "INSERT INTO conversation_messages (thread_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (thread_id, role, content, now),
        )
        conn.commit()
    finally:
        conn.close()


def get_conversation_history(
    thread_id: str,
    settings: Settings | None = None,
) -> list[dict[str, str]]:
    """Retrieve persisted conversation turns for a given investigation thread."""
    cfg = settings or get_settings()
    if not cfg.state_db_path.exists():
        return []
    conn = _connect(cfg)
    try:
        rows = conn.execute(
            "SELECT role, content, created_at FROM conversation_messages WHERE thread_id = ? ORDER BY id ASC",
            (thread_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
