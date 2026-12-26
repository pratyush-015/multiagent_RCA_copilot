"""Rerankers for SentinelAI RAG: neural CrossEncoder (when cached) and deterministic fallback."""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod

from sentinelai.schemas import RetrievedChunk


class BaseReranker(ABC):
    """Extensible reranker interface (cross-encoder / LLM / lexical fallback)."""

    name: str = "base"

    @abstractmethod
    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """Rerank retrieved chunks for the given query and return top_k."""


class NoOpReranker(BaseReranker):
    """Default pass-through reranker preserving Reciprocal Rank Fusion ordering."""

    name = "none"

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        return chunks[:top_k]


class LexicalCrossScoreReranker(BaseReranker):
    """Fast deterministic query-chunk cross-scorer used when neural weights are unavailable.

    Combines exact unigram overlap, bigram overlap, title/error-code boost, and
    normalized RRF prior. Explicitly reports its backend name so results are never
    misrepresented as neural cross-encoder scoring.
    """

    name = "lexical-cross-score-fallback"

    @staticmethod
    def _toks(text: str) -> list[str]:
        return re.findall(r"[a-z0-9_]{2,}", text.lower())

    @staticmethod
    def _bigrams(tokens: list[str]) -> set[str]:
        return {f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)}

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        if not chunks:
            return []
        q_tokens = self._toks(query)
        q_set = set(q_tokens)
        q_bigrams = self._bigrams(q_tokens)
        q_codes = set(re.findall(r"\berr_[a-z0-9_]+\b", query.lower()))
        max_rrf = max((c.rrf_score for c in chunks), default=1.0) or 1.0

        scored: list[RetrievedChunk] = []
        for ch in chunks:
            d_tokens = self._toks(ch.text)
            d_set = set(d_tokens)
            title_set = set(self._toks(ch.title))
            d_bigrams = self._bigrams(d_tokens)

            uni_overlap = len(q_set & d_set) / max(1, len(q_set))
            bi_overlap = len(q_bigrams & d_bigrams) / max(1, len(q_bigrams)) if q_bigrams else 0.0
            title_overlap = len(q_set & title_set) / max(1, len(title_set))
            code_bonus = 0.25 if (q_codes and any(code in ch.text.lower() for code in q_codes)) else 0.0
            rrf_prior = ch.rrf_score / max_rrf

            score = round(
                0.42 * uni_overlap + 0.18 * bi_overlap + 0.15 * title_overlap + 0.25 * rrf_prior + code_bonus,
                5,
            )
            scored.append(
                ch.model_copy(
                    update={"rerank_score": score, "reranker_backend": self.name}
                )
            )

        scored.sort(key=lambda c: (c.rerank_score or 0.0, c.rrf_score), reverse=True)
        return scored[:top_k]


class CrossEncoderReranker(BaseReranker):
    """SentenceTransformers CrossEncoder reranker (e.g., ms-marco-MiniLM-L-6-v2)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self._model = CrossEncoder(model_name, local_files_only=True)

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        if not chunks:
            return []
        pairs = [(query, ch.text) for ch in chunks]
        scores = self._model.predict(pairs, show_progress_bar=False)
        rescored = [
            ch.model_copy(
                update={"rerank_score": round(float(sc), 5), "reranker_backend": self.name}
            )
            for ch, sc in zip(chunks, scores)
        ]
        rescored.sort(key=lambda c: (c.rerank_score or 0.0, c.rrf_score), reverse=True)
        return rescored[:top_k]


_RERANKER_CACHE: dict[str, BaseReranker] = {}


def create_reranker(
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    allow_fallback: bool = True,
) -> BaseReranker:
    """Create or return a cached reranker (CrossEncoder if locally cached, else lexical fallback)."""
    cache_key = f"{model_name}::fallback={allow_fallback}"
    if cache_key in _RERANKER_CACHE:
        return _RERANKER_CACHE[cache_key]

    if model_name in ("none", "noop"):
        rr: BaseReranker = NoOpReranker()
    elif model_name in ("lexical", "fallback", "lexical-cross-score"):
        rr = LexicalCrossScoreReranker()
    else:
        try:
            rr = CrossEncoderReranker(model_name=model_name)
        except Exception:
            if not allow_fallback:
                raise
            rr = LexicalCrossScoreReranker()

    _RERANKER_CACHE[cache_key] = rr
    return rr
