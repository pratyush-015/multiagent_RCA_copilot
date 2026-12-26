"""Context metrics, leakage auditing, and optional Ragas LLM-as-judge integration."""

from __future__ import annotations

import re
from typing import Any

from sentinelai.config import Settings


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]{3,}", text.lower()))


def compute_context_precision_at_k(
    retrieved_doc_ids: list[str],
    expected_doc_ids: list[str],
    retrieved_rc_keys: list[str] | None = None,
    ground_truth_rc: str | None = None,
    k: int = 5,
) -> float:
    """Rank-weighted Context Precision@K (Mean Average Precision over relevant contexts).

    A retrieved chunk counts as relevant if its doc_id is in expected_doc_ids OR
    (when root-cause metadata is supplied) its root_cause_key matches ground_truth_rc.
    """
    top_ids = retrieved_doc_ids[:k]
    if not top_ids:
        return 0.0
    expected_set = set(expected_doc_ids)
    relevant_hits = 0
    prec_sum = 0.0

    for rank, doc_id in enumerate(top_ids, start=1):
        rc_match = bool(
            retrieved_rc_keys
            and ground_truth_rc
            and rank - 1 < len(retrieved_rc_keys)
            and retrieved_rc_keys[rank - 1] == ground_truth_rc
        )
        if doc_id in expected_set or rc_match:
            relevant_hits += 1
            prec_sum += relevant_hits / rank

    return round(prec_sum / relevant_hits, 4) if relevant_hits else 0.0


def compute_context_recall_at_k(
    retrieved_doc_ids: list[str],
    expected_doc_ids: list[str],
    k: int = 5,
) -> float:
    """Fraction of ground-truth required documents covered in top-K retrieved context."""
    if not expected_doc_ids:
        return 0.0
    top_set = set(retrieved_doc_ids[:k])
    hits = sum(1 for d in expected_doc_ids if d in top_set)
    return round(hits / len(expected_doc_ids), 4)


def compute_lexical_grounding_proxies(
    query: str,
    answer_text: str,
    contexts: list[str],
) -> dict[str, float]:
    """Deterministic lexical overlap proxies (NOT Ragas LLM-as-judge metrics).

    Explicitly labeled as proxies so evaluators never confuse them with LLM
    faithfulness or answer relevance scores.
    """
    ans_toks = _word_set(answer_text)
    ctx_toks = _word_set(" ".join(contexts))
    q_toks = _word_set(query)

    grounding_proxy = len(ans_toks & ctx_toks) / max(1, len(ans_toks))
    relevance_proxy = len(ans_toks & q_toks) / max(1, len(q_toks))
    return {
        "faithfulness_lexical_proxy": round(grounding_proxy, 4),
        "answer_relevance_lexical_proxy": round(relevance_proxy, 4),
    }


def audit_benchmark_leakage(
    eval_incidents: list[dict[str, Any]],
    train_incident_ids: set[str],
    indexed_chunks: list[Any],
    max_jaccard_allowed: float = 0.70,
) -> dict[str, Any]:
    """Audit train/index/evaluation separation to detect direct answer leakage."""
    eval_ids = {inc["incident_id"] for inc in eval_incidents}
    id_overlap_train = sorted(eval_ids & train_incident_ids)
    indexed_doc_ids = {getattr(ch, "doc_id", "") for ch in indexed_chunks}
    id_overlap_index = sorted(eval_ids & indexed_doc_ids)

    chunk_tok_sets = [
        (getattr(ch, "doc_id", ""), _word_set(getattr(ch, "text", "")))
        for ch in indexed_chunks
    ]
    near_dups: list[dict[str, Any]] = []
    max_sim = 0.0

    for inc in eval_incidents:
        inc_toks = _word_set(inc["description"])
        for doc_id, c_toks in chunk_tok_sets:
            if not inc_toks or not c_toks:
                continue
            sim = len(inc_toks & c_toks) / len(inc_toks | c_toks)
            if sim > max_sim:
                max_sim = sim
            if sim >= max_jaccard_allowed:
                near_dups.append(
                    {
                        "eval_incident_id": inc["incident_id"],
                        "indexed_doc_id": doc_id,
                        "jaccard_similarity": round(sim, 4),
                    }
                )

    violations = len(id_overlap_train) + len(id_overlap_index) + len(near_dups)
    return {
        "leakage_violations": violations,
        "train_eval_id_overlap": id_overlap_train,
        "index_eval_id_overlap": id_overlap_index,
        "near_duplicate_chunks": near_dups,
        "max_description_chunk_jaccard": round(max_sim, 4),
        "threshold": max_jaccard_allowed,
        "passed": violations == 0,
    }


def try_evaluate_with_ragas(
    samples: list[dict[str, Any]],
    settings: Settings,
) -> dict[str, Any]:
    """Run genuine Ragas evaluation if `ragas` and an LLM judge API key are available.

    Otherwise returns explicit NOT_EVALUATED statuses without manufacturing scores.
    """
    has_key = bool(settings.gemini_api_key or settings.openai_api_key)
    try:
        import ragas  # type: ignore[import-not-found]
        from datasets import Dataset  # type: ignore[import-not-found]
        from ragas.metrics import (  # type: ignore[import-not-found]
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except Exception:
        return {
            "ragas_executed": False,
            "status": "NOT_EVALUATED (ragas package not installed)",
            "faithfulness": "NOT_EVALUATED",
            "answer_relevance": "NOT_EVALUATED",
            "context_precision_llm": "NOT_EVALUATED",
            "context_recall_llm": "NOT_EVALUATED",
        }

    if not has_key:
        return {
            "ragas_executed": False,
            "status": "NOT_EVALUATED (no LLM judge API key configured)",
            "faithfulness": "NOT_EVALUATED",
            "answer_relevance": "NOT_EVALUATED",
            "context_precision_llm": "NOT_EVALUATED",
            "context_recall_llm": "NOT_EVALUATED",
        }

    try:
        ds = Dataset.from_list(samples)
        result = ragas.evaluate(
            ds,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        )
        scores = dict(result)
        return {
            "ragas_executed": True,
            "status": "evaluated",
            "faithfulness": scores.get("faithfulness"),
            "answer_relevance": scores.get("answer_relevancy"),
            "context_precision_llm": scores.get("context_precision"),
            "context_recall_llm": scores.get("context_recall"),
        }
    except Exception as exc:
        return {
            "ragas_executed": False,
            "status": f"NOT_EVALUATED (ragas error: {type(exc).__name__}: {exc})",
            "faithfulness": "NOT_EVALUATED",
            "answer_relevance": "NOT_EVALUATED",
            "context_precision_llm": "NOT_EVALUATED",
            "context_recall_llm": "NOT_EVALUATED",
        }
