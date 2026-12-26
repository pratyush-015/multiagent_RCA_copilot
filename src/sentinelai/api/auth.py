"""JWT authentication, RBAC authorization, safe tool permissions, and security audit helper."""

from __future__ import annotations

import json
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from sentinelai.config import Settings
from sentinelai.db.models import SecurityAuditDB, UserDB

bearer_scheme = HTTPBearer(auto_error=False)

# Safe tool permission matrix: NO role is ever permitted to execute arbitrary shell commands.
ROLE_ALLOWED_TOOLS: dict[str, list[str]] = {
    "viewer": ["read_investigations", "search_knowledge", "read_evaluation"],
    "sre": [
        "read_investigations",
        "search_knowledge",
        "read_evaluation",
        "run_investigation",
        "query_logs",
        "query_metrics",
        "query_traces",
        "submit_human_approval",
        "read_approval_audit",
    ],
    "admin": [
        "read_investigations",
        "search_knowledge",
        "read_evaluation",
        "run_investigation",
        "query_logs",
        "query_metrics",
        "query_traces",
        "submit_human_approval",
        "read_approval_audit",
        "read_security_audit",
        "manage_users",
        "clear_cache",
    ],
}

_EPHEMERAL_DEV_SECRET = secrets.token_urlsafe(32)


def get_jwt_secret(settings: Settings) -> str:
    """Return configured JWT secret or process-local ephemeral secret for dev."""
    return settings.jwt_secret.strip() or _EPHEMERAL_DEV_SECRET


def create_access_token(
    username: str,
    role: str,
    settings: Settings,
) -> str:
    now = datetime.now(timezone.utc)
    exp = now + timedelta(minutes=settings.jwt_expire_minutes)
    payload = {
        "sub": username,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    return jwt.encode(payload, get_jwt_secret(settings), algorithm=settings.jwt_algorithm)


def decode_access_token(token: str, settings: Settings) -> dict[str, Any]:
    return jwt.decode(
        token,
        get_jwt_secret(settings),
        algorithms=[settings.jwt_algorithm],
    )


def record_security_audit(
    db: Session,
    event_type: str,
    actor: str,
    actor_role: str,
    resource: str,
    details: dict[str, Any] | None = None,
) -> SecurityAuditDB:
    entry = SecurityAuditDB(
        event_type=event_type,
        actor=actor,
        actor_role=actor_role,
        resource=resource,
        details_json=json.dumps(details or {}, default=str),
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


def has_tool_permission(role: str, tool_name: str) -> bool:
    """Check whether a role is explicitly permitted to invoke a tool."""
    allowed = ROLE_ALLOWED_TOOLS.get(role, [])
    return tool_name in allowed


def make_auth_dependencies(get_settings_fn, get_db_fn):
    """Build FastAPI auth dependencies bound to the app's settings and DB provider."""

    def get_current_user(
        creds: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
        db: Session = Depends(get_db_fn),
        settings: Settings = Depends(get_settings_fn),
    ) -> UserDB:
        if creds is None or not creds.credentials:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication credentials required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        try:
            payload = decode_access_token(creds.credentials, settings)
            username = str(payload.get("sub", ""))
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired access token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        user = db.execute(select(UserDB).where(UserDB.username == username)).scalar_one_or_none()
        if user is None or not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User account not found or inactive.",
            )
        return user

    def require_roles(*allowed_roles: str):
        def _checker(
            user: UserDB = Depends(get_current_user),
            db: Session = Depends(get_db_fn),
        ) -> UserDB:
            if user.role not in allowed_roles:
                record_security_audit(
                    db=db,
                    event_type="authorization_denied",
                    actor=user.username,
                    actor_role=user.role,
                    resource=f"roles:{','.join(allowed_roles)}",
                    details={"reason": "insufficient_role"},
                )
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Role '{user.role}' is not authorized. Required: {list(allowed_roles)}.",
                )
            return user

        return _checker

    return get_current_user, require_roles
