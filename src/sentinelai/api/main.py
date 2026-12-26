"""FastAPI production-oriented REST backend for SentinelAI."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from sentinelai.agents.graph import resume_investigation, run_investigation
from sentinelai.agents.knowledge import get_shared_retriever
from sentinelai.agents.llm_adapter import inspect_llm_configuration
from sentinelai.agents.safety_gate import record_approval_decision
from sentinelai.api.auth import (
    ROLE_ALLOWED_TOOLS,
    create_access_token,
    make_auth_dependencies,
    record_security_audit,
)
from sentinelai.api.cache import TTLCache
from sentinelai.api.logging_setup import configure_logging, get_logger
from sentinelai.api.schemas import (
    ApprovalAuditOut,
    ApprovalDecisionRequest,
    CreateInvestigationRequest,
    InvestigationSummaryOut,
    LoginRequest,
    RegisterRequest,
    SecurityAuditOut,
    TokenResponse,
    UserOut,
)
from sentinelai.config import Settings, get_settings
from sentinelai.db.models import ApprovalAuditDB, InvestigationDB, SecurityAuditDB, UserDB
from sentinelai.db.session import get_db_manager, hash_password, verify_password


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the SentinelAI FastAPI application."""
    cfg = settings or get_settings()
    cfg.ensure_directories()
    configure_logging()
    logger = get_logger("sentinelai.api")

    db_manager = get_db_manager(cfg)
    cache = TTLCache(ttl_seconds=cfg.cache_ttl_seconds, max_size=cfg.cache_max_size)
    limiter = Limiter(key_func=get_remote_address, default_limits=[cfg.rate_limit_default])

    def _get_settings() -> Settings:
        return cfg

    def _get_db():
        yield from db_manager.get_session()

    get_current_user, require_roles = make_auth_dependencies(_get_settings, _get_db)

    app = FastAPI(
        title="SentinelAI API",
        version="0.2.0",
        description=(
            "Production-oriented REST backend for SentinelAI Multi-Agent Incident RCA. "
            "Supports JWT auth, RBAC, PostgreSQL/SQLite persistence, cached hybrid RAG, "
            "LangGraph interrupt/resume approvals, rate limiting, and audit logging."
        ),
    )
    app.state.limiter = limiter
    app.state.cache = cache
    app.state.db_manager = db_manager
    app.state.settings = cfg

    # CORS configured for Streamlit + future React frontend (localhost:3000 / 5173)
    origins = [o.strip() for o in cfg.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Structured request logging + X-Request-ID middleware
    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        t0 = time.perf_counter()
        response = await call_next(request)
        dur_ms = round((time.perf_counter() - t0) * 1000, 2)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            "http_request",
            request_id=req_id,
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=dur_ms,
        )
        return response

    # Consistent JSON error handlers
    @app.exception_handler(RateLimitExceeded)
    async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={
                "error": "rate_limit_exceeded",
                "detail": str(exc.detail),
                "request_id": getattr(request.state, "request_id", ""),
            },
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": "http_error",
                "detail": exc.detail,
                "request_id": getattr(request.state, "request_id", ""),
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "validation_error",
                "detail": exc.errors(),
                "request_id": getattr(request.state, "request_id", ""),
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        req_id = getattr(request.state, "request_id", "")
        logger.error("unhandled_exception", request_id=req_id, error=str(exc))
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "internal_server_error",
                "detail": "An unexpected error occurred.",
                "request_id": req_id,
            },
        )

    # ------------------------------------------------------------------
    # HEALTH ENDPOINTS
    # ------------------------------------------------------------------
    @app.get("/health/live", tags=["health"])
    def health_live() -> dict[str, str]:
        return {"status": "alive", "service": "sentinelai-api"}

    @app.get("/health/ready", tags=["health"])
    def health_ready() -> JSONResponse:
        db_ok = db_manager.check_health()
        llm_status = inspect_llm_configuration(cfg)
        qdrant_ok = False
        try:
            retriever = get_shared_retriever(cfg)
            qdrant_ok = retriever.vector_store.collection_exists_and_populated()
        except Exception:
            qdrant_ok = False
        overall = db_ok and qdrant_ok
        payload = {
            "status": "ready" if overall else "degraded",
            "database": "ok" if db_ok else "error",
            "qdrant": "ok" if qdrant_ok else "error",
            "llm_mode": llm_status.mode,
            "llm_provider": llm_status.provider,
            "cache": cache.stats(),
        }
        return JSONResponse(
            status_code=status.HTTP_200_OK if overall else status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload,
        )

    # ------------------------------------------------------------------
    # AUTHENTICATION & USER ENDPOINTS
    # ------------------------------------------------------------------
    @app.post("/api/v1/auth/register", response_model=UserOut, status_code=201, tags=["auth"])
    @limiter.limit(cfg.rate_limit_sensitive)
    def register(
        request: Request,
        body: RegisterRequest,
        db: Session = Depends(_get_db),
    ) -> UserOut:
        existing = db.execute(
            select(UserDB).where((UserDB.username == body.username) | (UserDB.email == body.email))
        ).scalar_one_or_none()
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Username or email already registered.",
            )
        # Always assign least-privilege 'viewer' role on self-registration
        user = UserDB(
            username=body.username,
            email=body.email,
            password_hash=hash_password(body.password),
            role="viewer",
            is_active=True,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        record_security_audit(
            db, "user_registered", user.username, user.role, f"user:{user.username}"
        )
        return UserOut(
            id=user.id,
            username=user.username,
            email=user.email,
            role=user.role,
            is_active=user.is_active,
            allowed_tools=ROLE_ALLOWED_TOOLS.get(user.role, []),
        )

    @app.post("/api/v1/auth/login", response_model=TokenResponse, tags=["auth"])
    @limiter.limit(cfg.rate_limit_sensitive)
    def login(
        request: Request,
        body: LoginRequest,
        db: Session = Depends(_get_db),
    ) -> TokenResponse:
        user = db.execute(
            select(UserDB).where(UserDB.username == body.username)
        ).scalar_one_or_none()
        if user is None or not user.is_active or not verify_password(body.password, user.password_hash):
            record_security_audit(
                db, "login_failed", body.username, "anonymous", "/api/v1/auth/login"
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password.",
            )
        token = create_access_token(user.username, user.role, cfg)
        record_security_audit(db, "login_success", user.username, user.role, "/api/v1/auth/login")
        return TokenResponse(
            access_token=token,
            username=user.username,
            role=user.role,
            allowed_tools=ROLE_ALLOWED_TOOLS.get(user.role, []),
        )

    @app.get("/api/v1/auth/me", response_model=UserOut, tags=["auth"])
    def me(user: UserDB = Depends(get_current_user)) -> UserOut:
        return UserOut(
            id=user.id,
            username=user.username,
            email=user.email,
            role=user.role,
            is_active=user.is_active,
            allowed_tools=ROLE_ALLOWED_TOOLS.get(user.role, []),
        )

    # ------------------------------------------------------------------
    # INVESTIGATIONS (PERSISTED + RBAC + APPROVAL INTERRUPT/RESUME)
    # ------------------------------------------------------------------
    @app.post("/api/v1/investigations", status_code=201, tags=["investigations"])
    @limiter.limit(cfg.rate_limit_sensitive)
    def create_investigation(
        request: Request,
        body: CreateInvestigationRequest,
        user: UserDB = Depends(require_roles("sre", "admin")),
        db: Session = Depends(_get_db),
    ) -> dict[str, Any]:
        result = run_investigation(
            incident_description=body.incident_description,
            incident_id=body.incident_id,
            incident_title=body.incident_title,
            requested_service=body.requested_service,
            requested_severity=body.requested_severity,
            telemetry_source=body.telemetry_source,
            incident_type_filter=body.incident_type_filter,
            date_from_filter=body.date_from_filter,
            date_to_filter=body.date_to_filter,
            enable_interrupt=body.enable_interrupt,
            persist_history=True,
            settings=cfg,
        )

        triage = result.get("triage") or {}
        top1 = (result.get("hypotheses") or [{}])[0]
        gate = result.get("safety_gate") or {}
        row = InvestigationDB(
            thread_id=result["thread_id"],
            incident_id=result.get("incident_id", ""),
            incident_title=result.get("incident_title", ""),
            incident_description=body.incident_description,
            telemetry_source=body.telemetry_source,
            service=triage.get("affected_service", "unknown"),
            severity=triage.get("classified_severity", "HIGH"),
            top_hypothesis=top1.get("root_cause_label", "Unknown"),
            confidence=float(top1.get("confidence", 0.0)),
            approval_status=gate.get("approval_status", "PENDING"),
            checkpoint_status=result.get("_checkpoint_status", "completed"),
            owner_username=user.username,
            state_json=json.dumps(result, default=str),
        )
        db.add(row)
        db.commit()
        record_security_audit(
            db,
            "investigation_created",
            user.username,
            user.role,
            f"thread:{row.thread_id}",
            {"incident_id": row.incident_id, "telemetry_source": row.telemetry_source},
        )
        return result

    @app.get(
        "/api/v1/investigations",
        response_model=list[InvestigationSummaryOut],
        tags=["investigations"],
    )
    def list_investigations(
        limit: int = Query(default=25, ge=1, le=100),
        service: str | None = None,
        approval_status: str | None = None,
        user: UserDB = Depends(get_current_user),
        db: Session = Depends(_get_db),
    ) -> list[InvestigationSummaryOut]:
        stmt = select(InvestigationDB).order_by(desc(InvestigationDB.updated_at)).limit(limit)
        if service:
            stmt = stmt.where(InvestigationDB.service == service)
        if approval_status:
            stmt = stmt.where(InvestigationDB.approval_status == approval_status.upper())
        rows = db.execute(stmt).scalars().all()
        return [
            InvestigationSummaryOut(
                thread_id=r.thread_id,
                incident_id=r.incident_id,
                incident_title=r.incident_title,
                telemetry_source=r.telemetry_source,
                service=r.service,
                severity=r.severity,
                top_hypothesis=r.top_hypothesis,
                confidence=r.confidence,
                approval_status=r.approval_status,
                checkpoint_status=r.checkpoint_status,
                owner_username=r.owner_username,
                updated_at=r.updated_at.isoformat(),
            )
            for r in rows
        ]

    @app.get("/api/v1/investigations/{thread_id}", tags=["investigations"])
    def get_investigation(
        thread_id: str,
        user: UserDB = Depends(get_current_user),
        db: Session = Depends(_get_db),
    ) -> dict[str, Any]:
        row = db.execute(
            select(InvestigationDB).where(InvestigationDB.thread_id == thread_id)
        ).scalar_one_or_none()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Investigation thread '{thread_id}' not found.")
        return json.loads(row.state_json)

    @app.post("/api/v1/investigations/{thread_id}/approval", tags=["investigations"])
    def submit_approval(
        thread_id: str,
        body: ApprovalDecisionRequest,
        user: UserDB = Depends(require_roles("sre", "admin")),
        db: Session = Depends(_get_db),
    ) -> dict[str, Any]:
        row = db.execute(
            select(InvestigationDB).where(InvestigationDB.thread_id == thread_id)
        ).scalar_one_or_none()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Investigation thread '{thread_id}' not found.")

        state = json.loads(row.state_json)
        if row.checkpoint_status == "paused_awaiting_approval":
            try:
                resumed = resume_investigation(
                    thread_id=thread_id,
                    decision=body.decision,
                    reviewer=user.username,
                    notes=body.notes,
                    settings=cfg,
                )
                dec = resumed.get("human_decision", {})
                approval_id = str(dec.get("approval_id", f"APR-{uuid.uuid4().hex[:8].upper()}"))
                state = resumed
            except Exception:
                rec = record_approval_decision(
                    investigation_state=state,
                    decision=body.decision,
                    reviewer=user.username,
                    notes=body.notes,
                    settings=cfg,
                )
                approval_id = rec.approval_id
                state.setdefault("safety_gate", {})["approval_status"] = body.decision
        else:
            rec = record_approval_decision(
                investigation_state=state,
                decision=body.decision,
                reviewer=user.username,
                notes=body.notes,
                settings=cfg,
            )
            approval_id = rec.approval_id
            state.setdefault("safety_gate", {})["approval_status"] = body.decision

        row.approval_status = body.decision
        row.checkpoint_status = "completed"
        row.state_json = json.dumps(state, default=str)

        audit = ApprovalAuditDB(
            approval_id=approval_id,
            thread_id=thread_id,
            incident_id=row.incident_id,
            decision=body.decision,
            reviewer=user.username,
            reviewer_role=user.role,
            risk_level=str((state.get("safety_gate") or {}).get("risk_level", "MEDIUM")),
            notes=body.notes,
            simulated_only=True,
        )
        db.add(audit)
        db.commit()
        record_security_audit(
            db,
            "human_approval_recorded",
            user.username,
            user.role,
            f"thread:{thread_id}",
            {"approval_id": approval_id, "decision": body.decision},
        )
        return {
            "approval_id": approval_id,
            "thread_id": thread_id,
            "decision": body.decision,
            "reviewer": user.username,
            "simulated_only": True,
        }

    # ------------------------------------------------------------------
    # CACHED HYBRID KNOWLEDGE SEARCH
    # ------------------------------------------------------------------
    @app.get("/api/v1/knowledge/search", tags=["knowledge"])
    def search_knowledge(
        query: str = Query(min_length=2, max_length=500),
        top_k: int = Query(default=5, ge=1, le=20),
        service: str | None = None,
        incident_type: str | None = None,
        severity: str | None = None,
        doc_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        strict_filter: bool = False,
        use_reranking: bool = True,
        use_query_rewriting: bool = True,
        user: UserDB = Depends(get_current_user),
    ) -> dict[str, Any]:
        cache_key = cache.build_key(
            "knowledge_search",
            {
                "query": query,
                "top_k": top_k,
                "service": service,
                "incident_type": incident_type,
                "severity": severity,
                "doc_type": doc_type,
                "date_from": date_from,
                "date_to": date_to,
                "strict_filter": strict_filter,
                "use_reranking": use_reranking,
                "use_query_rewriting": use_query_rewriting,
            },
        )
        hit, cached_val = cache.get(cache_key)
        if hit:
            return {"cached": True, "results": cached_val}

        retriever = get_shared_retriever(cfg)
        chunks = retriever.search(
            query=query,
            top_k=top_k,
            service=service,
            incident_type=incident_type,
            severity=severity,
            doc_type=doc_type,
            date_from=date_from,
            date_to=date_to,
            strict_filter=strict_filter,
            use_reranking=use_reranking,
            use_query_rewriting=use_query_rewriting,
        )
        payload = [c.model_dump() for c in chunks]
        cache.set(cache_key, payload)
        return {"cached": False, "results": payload}

    # ------------------------------------------------------------------
    # EVALUATION SUMMARY
    # ------------------------------------------------------------------
    @app.get("/api/v1/evaluation/summary", tags=["evaluation"])
    def evaluation_summary(user: UserDB = Depends(get_current_user)) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, fname in (
            ("p0_eval", "evaluation_results.json"),
            ("rag_ablation", "rag_ablation_results.json"),
            ("benchmark_54", "benchmark_results_54.json"),
        ):
            p = cfg.artifacts_dir / fname
            if p.exists():
                out[key] = json.loads(p.read_text(encoding="utf-8"))
        return out

    # ------------------------------------------------------------------
    # AUDIT & ADMIN ENDPOINTS (RBAC)
    # ------------------------------------------------------------------
    @app.get(
        "/api/v1/audit/approvals",
        response_model=list[ApprovalAuditOut],
        tags=["audit"],
    )
    def list_approval_audits(
        limit: int = Query(default=50, ge=1, le=200),
        user: UserDB = Depends(require_roles("sre", "admin")),
        db: Session = Depends(_get_db),
    ) -> list[ApprovalAuditOut]:
        rows = (
            db.execute(select(ApprovalAuditDB).order_by(desc(ApprovalAuditDB.decided_at)).limit(limit))
            .scalars()
            .all()
        )
        return [
            ApprovalAuditOut(
                approval_id=r.approval_id,
                thread_id=r.thread_id,
                incident_id=r.incident_id,
                decision=r.decision,
                reviewer=r.reviewer,
                reviewer_role=r.reviewer_role,
                risk_level=r.risk_level,
                notes=r.notes,
                simulated_only=r.simulated_only,
                decided_at=r.decided_at.isoformat(),
            )
            for r in rows
        ]

    @app.get(
        "/api/v1/audit/security",
        response_model=list[SecurityAuditOut],
        tags=["audit"],
    )
    def list_security_audits(
        limit: int = Query(default=50, ge=1, le=200),
        user: UserDB = Depends(require_roles("admin")),
        db: Session = Depends(_get_db),
    ) -> list[SecurityAuditOut]:
        rows = (
            db.execute(select(SecurityAuditDB).order_by(desc(SecurityAuditDB.created_at)).limit(limit))
            .scalars()
            .all()
        )
        return [
            SecurityAuditOut(
                id=r.id,
                event_type=r.event_type,
                actor=r.actor,
                actor_role=r.actor_role,
                resource=r.resource,
                details=json.loads(r.details_json or "{}"),
                created_at=r.created_at.isoformat(),
            )
            for r in rows
        ]

    @app.get("/api/v1/users", response_model=list[UserOut], tags=["admin"])
    def list_users(
        user: UserDB = Depends(require_roles("admin")),
        db: Session = Depends(_get_db),
    ) -> list[UserOut]:
        rows = db.execute(select(UserDB).order_by(UserDB.id)).scalars().all()
        return [
            UserOut(
                id=r.id,
                username=r.username,
                email=r.email,
                role=r.role,
                is_active=r.is_active,
                allowed_tools=ROLE_ALLOWED_TOOLS.get(r.role, []),
            )
            for r in rows
        ]

    @app.post("/api/v1/admin/cache/clear", tags=["admin"])
    def clear_cache(
        user: UserDB = Depends(require_roles("admin")),
        db: Session = Depends(_get_db),
    ) -> dict[str, Any]:
        removed = cache.clear()
        record_security_audit(
            db, "cache_cleared", user.username, user.role, "cache:ttl", {"entries_removed": removed}
        )
        return {"cleared": True, "entries_removed": removed}

    return app


app = create_app()
