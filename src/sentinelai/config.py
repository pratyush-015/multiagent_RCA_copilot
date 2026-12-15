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
    llm_provider: str = os.getenv("SENTINEL_LLM_PROVIDER", "none")
    llm_model: str = os.getenv("SENTINEL_LLM_MODEL", "none")

    embedding_model: str = os.getenv(
        "SENTINEL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    allow_embedding_fallback: bool = (
        os.getenv("SENTINEL_ALLOW_EMBEDDING_FALLBACK", "true").lower() == "true"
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
