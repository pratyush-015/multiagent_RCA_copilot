"""SQLAlchemy 2.0 ORM models for SentinelAI backend (PostgreSQL / SQLite compatible)."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all SentinelAI ORM models."""


class UserDB(Base):
    """Authenticated user account with RBAC role."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False)
    email: Mapped[str] = mapped_column(String(160), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="viewer")  # admin | sre | viewer
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class InvestigationDB(Base):
    """Persisted multi-agent investigation record and full LangGraph state snapshot."""

    __tablename__ = "investigations"

    thread_id: Mapped[str] = mapped_column(String(100), primary_key=True)
    incident_id: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    incident_title: Mapped[str] = mapped_column(String(255), nullable=False)
    incident_description: Mapped[str] = mapped_column(Text, nullable=False)
    telemetry_source: Mapped[str] = mapped_column(String(32), nullable=False, default="synthetic")
    service: Mapped[str] = mapped_column(String(100), index=True, nullable=False, default="unknown")
    severity: Mapped[str] = mapped_column(String(20), index=True, nullable=False, default="HIGH")
    top_hypothesis: Mapped[str] = mapped_column(String(255), nullable=False, default="Unknown")
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    approval_status: Mapped[str] = mapped_column(String(20), index=True, nullable=False, default="PENDING")
    checkpoint_status: Mapped[str] = mapped_column(String(40), nullable=False, default="completed")
    owner_username: Mapped[str] = mapped_column(String(80), index=True, nullable=False, default="system")
    state_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)


class ApprovalAuditDB(Base):
    """Immutable audit log of human remediation approval/rejection decisions."""

    __tablename__ = "approval_audits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    approval_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    thread_id: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    incident_id: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    decision: Mapped[str] = mapped_column(String(20), nullable=False)
    reviewer: Mapped[str] = mapped_column(String(80), nullable=False)
    reviewer_role: Mapped[str] = mapped_column(String(20), nullable=False)
    risk_level: Mapped[str] = mapped_column(String(20), nullable=False, default="MEDIUM")
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    simulated_only: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class SecurityAuditDB(Base):
    """Security & authorization audit log (logins, denied requests, cache clears, approvals)."""

    __tablename__ = "security_audits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    actor: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    actor_role: Mapped[str] = mapped_column(String(20), nullable=False, default="anonymous")
    resource: Mapped[str] = mapped_column(String(255), nullable=False)
    details_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
