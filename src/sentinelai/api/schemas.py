"""Pydantic v2 request and response schemas for the SentinelAI FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from sentinelai.schemas import Severity, TelemetrySource


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: str = Field(min_length=5, max_length=160)
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    role: str
    allowed_tools: list[str]


class UserOut(BaseModel):
    id: int
    username: str
    email: str
    role: str
    is_active: bool
    allowed_tools: list[str] = Field(default_factory=list)


class CreateInvestigationRequest(BaseModel):
    incident_description: str = Field(min_length=5, max_length=4000)
    incident_id: str | None = Field(default=None, max_length=80)
    incident_title: str | None = Field(default=None, max_length=200)
    requested_service: str | None = Field(default=None, max_length=100)
    requested_severity: Severity | None = None
    telemetry_source: TelemetrySource = "synthetic"
    incident_type_filter: str | None = Field(default=None, max_length=80)
    date_from_filter: str | None = Field(default=None, max_length=10)
    date_to_filter: str | None = Field(default=None, max_length=10)
    enable_interrupt: bool = True


class InvestigationSummaryOut(BaseModel):
    thread_id: str
    incident_id: str
    incident_title: str
    telemetry_source: str
    service: str
    severity: str
    top_hypothesis: str
    confidence: float
    approval_status: str
    checkpoint_status: str
    owner_username: str
    updated_at: str


class ApprovalDecisionRequest(BaseModel):
    decision: Literal["APPROVED", "REJECTED"]
    notes: str = Field(default="", max_length=1000)


class ApprovalAuditOut(BaseModel):
    approval_id: str
    thread_id: str
    incident_id: str
    decision: str
    reviewer: str
    reviewer_role: str
    risk_level: str
    notes: str
    simulated_only: bool
    decided_at: str


class SecurityAuditOut(BaseModel):
    id: int
    event_type: str
    actor: str
    actor_role: str
    resource: str
    details: dict[str, Any]
    created_at: str
