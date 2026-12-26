"""Centralized configuration for SentinelAI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Resolve project root relative to this file: src/sentinelai/config.py -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment with safe local defaults."""

    project_root: Path = PROJECT_ROOT
    mode: str = os.getenv("SENTINEL_MODE", "local_demo")
    # LLM configuration (Day 3: primary Google Gemini API, optional OpenAI/Anthropic)
    # Never hardcode API keys; read strictly from environment variables.
    llm_provider: str = os.getenv("SENTINEL_LLM_PROVIDER", "none")
    llm_model: str = os.getenv("SENTINEL_LLM_MODEL", "gemini-2.0-flash")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    llm_timeout_seconds: float = float(os.getenv("SENTINEL_LLM_TIMEOUT", "25.0"))
    llm_max_retries: int = int(os.getenv("SENTINEL_LLM_MAX_RETRIES", "2"))

    # Advanced RAG configuration (Day 2)
    embedding_model: str = os.getenv(
        "SENTINEL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    allow_embedding_fallback: bool = (
        os.getenv("SENTINEL_ALLOW_EMBEDDING_FALLBACK", "true").lower() == "true"
    )
    reranker_model: str = os.getenv(
        "SENTINEL_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    enable_query_rewriting: bool = (
        os.getenv("SENTINEL_ENABLE_QUERY_REWRITING", "true").lower() == "true"
    )
    enable_reranking: bool = (
        os.getenv("SENTINEL_ENABLE_RERANKING", "true").lower() == "true"
    )
    enable_contextual_chunking: bool = (
        os.getenv("SENTINEL_ENABLE_CONTEXTUAL_CHUNKING", "true").lower() == "true"
    )

    qdrant_path: Path = PROJECT_ROOT / os.getenv("SENTINEL_QDRANT_PATH", "data/qdrant")
    qdrant_collection: str = os.getenv("SENTINEL_QDRANT_COLLECTION", "sentinel_knowledge")
    qdrant_url: str = os.getenv("QDRANT_URL", "")
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "")

    data_dir: Path = PROJECT_ROOT / "data"
    demo_data_dir: Path = PROJECT_ROOT / "data" / "demo"
    live_data_dir: Path = PROJECT_ROOT / os.getenv("SENTINEL_LIVE_DATA_DIR", "data/live")
    knowledge_dir: Path = PROJECT_ROOT / "data" / "knowledge"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    approvals_file: Path = PROJECT_ROOT / "data" / "approvals.json"
    state_db_path: Path = PROJECT_ROOT / os.getenv(
        "SENTINEL_STATE_DB_PATH", "data/sentinel_state.db"
    )

    # Day 5: Backend API, PostgreSQL, Auth, RBAC, CORS & Caching
    database_url: str = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{(PROJECT_ROOT / 'data' / 'sentinel_backend.db').as_posix()}",
    )
    jwt_secret: str = os.getenv("SENTINEL_JWT_SECRET", "")
    jwt_algorithm: str = os.getenv("SENTINEL_JWT_ALGORITHM", "HS256")
    jwt_expire_minutes: int = int(os.getenv("SENTINEL_JWT_EXPIRE_MINUTES", "60"))
    cors_origins: str = os.getenv(
        "SENTINEL_CORS_ORIGINS", "http://localhost:3000,http://localhost:5173,http://localhost:8501"
    )
    cache_ttl_seconds: int = int(os.getenv("SENTINEL_CACHE_TTL_SECONDS", "120"))
    cache_max_size: int = int(os.getenv("SENTINEL_CACHE_MAX_SIZE", "256"))
    rate_limit_default: str = os.getenv("SENTINEL_RATE_LIMIT_DEFAULT", "60/minute")
    rate_limit_sensitive: str = os.getenv("SENTINEL_RATE_LIMIT_SENSITIVE", "15/minute")
    seed_demo_users: bool = os.getenv("SENTINEL_SEED_DEMO_USERS", "true").lower() == "true"

    # Day 1: Real OpenTelemetry & Prometheus observability settings
    telemetry_source: str = os.getenv("SENTINEL_TELEMETRY_SOURCE", "synthetic")
    prometheus_url: str = os.getenv("SENTINEL_PROMETHEUS_URL", "http://localhost:9090")
    jaeger_url: str = os.getenv("SENTINEL_JAEGER_URL", "http://localhost:16686")
    opensearch_url: str = os.getenv("SENTINEL_OPENSEARCH_URL", "http://localhost:9200")
    live_traces_file: Path = PROJECT_ROOT / os.getenv(
        "SENTINEL_LIVE_TRACES_FILE", "data/live/otel_traces.jsonl"
    )
    live_logs_file: Path = PROJECT_ROOT / os.getenv(
        "SENTINEL_LIVE_LOGS_FILE", "data/live/otel_logs.jsonl"
    )
    fault_events_file: Path = PROJECT_ROOT / os.getenv(
        "SENTINEL_FAULT_EVENTS_FILE", "data/live/fault_events.json"
    )
    otel_demo_dir: Path = PROJECT_ROOT / "infra" / "opentelemetry-demo"
    flagd_config_path: Path = (
        PROJECT_ROOT / "infra" / "opentelemetry-demo" / "src" / "flagd" / "demo.flagd.json"
    )

    random_seed: int = int(os.getenv("SENTINEL_RANDOM_SEED", "42"))

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for path in (
            self.data_dir,
            self.demo_data_dir,
            self.live_data_dir,
            self.knowledge_dir,
            self.qdrant_path,
            self.artifacts_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return an initialized Settings instance with required directories created."""
    settings = Settings()
    settings.ensure_directories()
    return settings
