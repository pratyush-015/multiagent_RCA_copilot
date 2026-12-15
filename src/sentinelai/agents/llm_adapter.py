"""P1-extensible LLM provider abstraction with explicit P0 deterministic mode."""

from __future__ import annotations

from dataclasses import dataclass

from sentinelai.config import Settings


@dataclass
class LLMClientStatus:
    """Describes the active reasoning backend (deterministic local vs external LLM)."""

    mode: str
    provider: str
    model: str
    is_llm_configured: bool
    notice: str


def inspect_llm_configuration(settings: Settings) -> LLMClientStatus:
    """Inspect environment settings to determine if a real LLM is configured.

    In P0 local_demo mode, no paid LLM API is used; all agent nodes run
    transparent deterministic logic and ML models.
    """
    provider = settings.llm_provider.lower().strip()
    if settings.mode == "local_demo" or provider in ("", "none", "local"):
        return LLMClientStatus(
            mode="local_demo",
            provider="none",
            model="none",
            is_llm_configured=False,
            notice=(
                "Running in deterministic local_demo mode (no external LLM API configured). "
                "Hypotheses are produced by Scikit-learn ML models, hybrid RAG, and deterministic rules."
            ),
        )
    # P1 hook: when an API provider is configured, check key presence without guessing
    return LLMClientStatus(
        mode=settings.mode,
        provider=provider,
        model=settings.llm_model,
        is_llm_configured=False,
        notice=(
            f"Provider '{provider}' configured, but P0 local MVP executes deterministic nodes. "
            "Connect LangChain ChatModel in P1 llm_adapter to enable live LLM synthesis."
        ),
    )
