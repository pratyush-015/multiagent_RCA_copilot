"""Metrics querying adapters supporting both synthetic CSV and live Prometheus."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from sentinelai.config import Settings, get_settings
from sentinelai.data.generators import load_demo_datasets
from sentinelai.schemas import TelemetrySource
from sentinelai.telemetry.prometheus_adapter import PrometheusClient


class BaseTelemetryProvider(ABC):
    """Extensible telemetry provider (synthetic local CSV or live Prometheus)."""

    @abstractmethod
    def get_metrics(self, incident_id: str | None = None, service: str | None = None) -> pd.DataFrame:
        """Fetch time-series metrics as a DataFrame."""


class LocalSyntheticTelemetryProvider(BaseTelemetryProvider):
    """P0 local synthetic telemetry provider backed by seeded CSV data."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def get_metrics(self, incident_id: str | None = None, service: str | None = None) -> pd.DataFrame:
        _, _, df = load_demo_datasets(settings=self.settings, auto_seed=True)
        if "telemetry_source" not in df.columns:
            df = df.copy()
            df["telemetry_source"] = "synthetic"
        if incident_id:
            sub = df[df["incident_id"] == incident_id].copy()
            if not sub.empty:
                return sub.sort_values("timestamp").reset_index(drop=True)
        if service:
            sub = df[df["service"] == service].copy()
            if not sub.empty:
                return sub.sort_values("timestamp").reset_index(drop=True)
        return df.iloc[0:0].copy()


class PrometheusTelemetryProvider(BaseTelemetryProvider):
    """Live telemetry provider querying Prometheus HTTP API."""

    def __init__(self, settings: Settings | None = None, lookback_minutes: int = 30) -> None:
        self.settings = settings or get_settings()
        self.lookback_minutes = lookback_minutes
        self.client = PrometheusClient(base_url=self.settings.prometheus_url)

    def get_metrics(self, incident_id: str | None = None, service: str | None = None) -> pd.DataFrame:
        return self.client.query_service_metrics_df(
            service=service,
            incident_id=incident_id or "LIVE-OTEL",
            lookback_minutes=self.lookback_minutes,
        )


def get_telemetry_provider(
    telemetry_source: TelemetrySource | str = "synthetic",
    settings: Settings | None = None,
) -> BaseTelemetryProvider:
    """Factory returning synthetic or live Prometheus telemetry provider."""
    if telemetry_source == "live_otel":
        return PrometheusTelemetryProvider(settings=settings)
    return LocalSyntheticTelemetryProvider(settings=settings)


def query_metrics(
    incident_id: str | None = None,
    service: str | None = None,
    settings: Settings | None = None,
    telemetry_source: TelemetrySource | str | None = None,
) -> pd.DataFrame:
    """Query time-series metrics from the selected telemetry source."""
    cfg = settings or get_settings()
    source = telemetry_source or cfg.telemetry_source
    provider = get_telemetry_provider(telemetry_source=source, settings=cfg)
    return provider.get_metrics(incident_id=incident_id, service=service)
