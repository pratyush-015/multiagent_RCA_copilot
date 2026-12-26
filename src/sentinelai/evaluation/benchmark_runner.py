"""Day 4: Leak-free 54-incident benchmark evaluation, ablation tables, charts & error analysis."""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sentinelai.agents.llm_adapter import inspect_llm_configuration
from sentinelai.config import Settings, get_settings
from sentinelai.data.benchmark_generator import generate_benchmark_dataset, load_benchmark_dataset
from sentinelai.data.generators import load_demo_datasets, load_knowledge_documents
from sentinelai.evaluation.metrics import _percentile, compute_mrr_at_k, compute_recall_at_k
from sentinelai.evaluation.rag_ablation import ABLATION_CONFIGS
from sentinelai.evaluation.ragas_adapter import (
    audit_benchmark_leakage,
    compute_context_precision_at_k,
    compute_context_recall_at_k,
    compute_lexical_grounding_proxies,
    try_evaluate_with_ragas,
)
from sentinelai.ml.anomaly_detection import detect_metric_anomalies
from sentinelai.ml.diagnosis import RootCauseMLClassifier, compute_rule_based_scores
from sentinelai.rag.hybrid_search import HybridRetriever
from sentinelai.rag.ingestion import chunk_knowledge_documents
from sentinelai.rag.vector_store import QdrantVectorStore
from sentinelai.schemas import ROOT_CAUSE_CATALOG


def _build_leak_free_retriever(cfg: Settings) -> tuple[HybridRetriever, dict[str, str]]:
    """Build a dedicated retriever excluding `incident_record` entries to prevent answer leakage."""
    all_docs = load_knowledge_documents(cfg, auto_seed=True)
    # Keep reusable pre-existing documents (runbooks, tech docs, log patterns, prior postmortems)
    corpus_docs = [d for d in all_docs if d.doc_type != "incident_record"]
    doc_rc_map = {d.doc_id: d.root_cause_key for d in corpus_docs}

    bench_cfg = Settings(
        qdrant_path=cfg.qdrant_path,
        qdrant_collection=f"{cfg.qdrant_collection}_bench54",
        embedding_model=cfg.embedding_model,
        allow_embedding_fallback=cfg.allow_embedding_fallback,
        reranker_model=cfg.reranker_model,
        enable_contextual_chunking=cfg.enable_contextual_chunking,
        enable_query_rewriting=cfg.enable_query_rewriting,
        enable_reranking=cfg.enable_reranking,
        data_dir=cfg.data_dir,
        demo_data_dir=cfg.demo_data_dir,
        knowledge_dir=cfg.knowledge_dir,
        artifacts_dir=cfg.artifacts_dir,
    )
    chunks = chunk_knowledge_documents(
        corpus_docs,
        contextual=bench_cfg.enable_contextual_chunking,
        deduplicate=True,
    )

    retriever = HybridRetriever(settings=bench_cfg, force_reindex=False)
    retriever.chunks = chunks
    retriever._chunk_payloads = [c.model_dump() for c in chunks]
    from rank_bm25 import BM25Okapi
    from sentinelai.rag.hybrid_search import _tokenize_bm25

    retriever._tokenized_corpus = [
        _tokenize_bm25(f"{c.title} {c.service} {c.incident_type} {c.severity} {c.doc_date} {c.text}")
        for c in chunks
    ]
    retriever._bm25 = BM25Okapi(retriever._tokenized_corpus)
    retriever.vector_store = QdrantVectorStore(settings=bench_cfg, embedder=retriever.vector_store.embedder)
    retriever.vector_store.recreate_and_index(chunks)
    return retriever, doc_rc_map


def _generate_charts(
    charts_dir: Path,
    rag_methods: list[dict[str, Any]],
    diagnosis_ablation: list[dict[str, Any]],
    difficulty_stats: dict[str, dict[str, Any]],
    per_rc_stats: dict[str, dict[str, Any]],
) -> list[str]:
    """Generate 3 benchmark PNG charts using matplotlib."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    plt.style.use("dark_background")

    # Chart 1: 5-way RAG Ablation
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor="#0B1120")
    labels = [m["name"].replace("_", "\n") for m in rag_methods]
    x = np.arange(len(labels))
    w = 0.25
    axes[0].bar(x - w, [m["recall_at_5"] for m in rag_methods], w, label="Recall@5", color="#38BDF8")
    axes[0].bar(x, [m["mrr_at_5"] for m in rag_methods], w, label="MRR@5", color="#34D399")
    axes[0].bar(x + w, [m["context_precision_at_5"] for m in rag_methods], w, label="Ctx Prec@5", color="#A78BFA")
    axes[0].set_ylim(0, 1.12)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_title("RAG Retrieval Quality (54 Held-Out Incidents)")
    axes[0].set_facecolor("#111827")
    axes[0].legend(fontsize=8)

    axes[1].bar(x - 0.17, [m["p50_latency_ms"] for m in rag_methods], 0.34, label="P50 (ms)", color="#F59E0B")
    axes[1].bar(x + 0.17, [m["p95_latency_ms"] for m in rag_methods], 0.34, label="P95 (ms)", color="#F43F5E")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_title("Retrieval Latency P50 / P95 (ms)")
    axes[1].set_facecolor("#111827")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    c1 = charts_dir / "rag_ablation_54.png"
    fig.savefig(c1, dpi=140, facecolor="#0B1120")
    plt.close(fig)
    saved.append(str(c1))

    # Chart 2: Diagnosis Ablation & Difficulty Breakdown
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor="#0B1120")
    d_labels = [d["method"] for d in diagnosis_ablation]
    dx = np.arange(len(d_labels))
    axes[0].bar(dx - 0.18, [d["top1_accuracy"] for d in diagnosis_ablation], 0.36, label="Top-1", color="#38BDF8")
    axes[0].bar(dx + 0.18, [d["top3_accuracy"] for d in diagnosis_ablation], 0.36, label="Top-3", color="#34D399")
    axes[0].set_ylim(0, 1.12)
    axes[0].set_xticks(dx)
    axes[0].set_xticklabels(d_labels, fontsize=9)
    axes[0].set_title("Diagnosis Ablation (ML vs Rules vs Hybrid)")
    axes[0].set_facecolor("#111827")
    axes[0].legend(fontsize=8)

    diffs = list(difficulty_stats.keys())
    fx = np.arange(len(diffs))
    axes[1].bar(fx - 0.18, [difficulty_stats[d]["top1_accuracy"] for d in diffs], 0.36, label="Top-1", color="#F59E0B")
    axes[1].bar(fx + 0.18, [difficulty_stats[d]["top3_accuracy"] for d in diffs], 0.36, label="Top-3", color="#A78BFA")
    axes[1].set_ylim(0, 1.12)
    axes[1].set_xticks(fx)
    axes[1].set_xticklabels(diffs, fontsize=9)
    axes[1].set_title("Hybrid Accuracy by Difficulty / Origin")
    axes[1].set_facecolor("#111827")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    c2 = charts_dir / "diagnosis_ablation_54.png"
    fig.savefig(c2, dpi=140, facecolor="#0B1120")
    plt.close(fig)
    saved.append(str(c2))

    # Chart 3: Per-Root-Cause Top-1 Accuracy
    rc_keys = sorted(per_rc_stats.keys())
    fig, ax = plt.subplots(figsize=(10, 5.2), facecolor="#0B1120")
    y = np.arange(len(rc_keys))
    vals = [per_rc_stats[k]["top1_accuracy"] for k in rc_keys]
    colors = ["#34D399" if v >= 0.8 else "#F59E0B" if v >= 0.5 else "#F43F5E" for v in vals]
    ax.barh(y, vals, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels([k.replace("_", " ") for k in rc_keys], fontsize=8)
    ax.set_xlim(0, 1.08)
    ax.set_title("Per-Root-Cause Top-1 Accuracy (Hybrid Full, 54 Held-Out Incidents)")
    ax.set_facecolor("#111827")
    fig.tight_layout()
    c3 = charts_dir / "per_root_cause_accuracy_54.png"
    fig.savefig(c3, dpi=140, facecolor="#0B1120")
    plt.close(fig)
    saved.append(str(c3))

    return saved


def run_54_incident_benchmark(
    settings: Settings | None = None,
    seed: int = 2026,
    write_artifacts: bool = True,
) -> dict[str, Any]:
    """Execute the full leak-free 54-incident benchmark with ablations, charts & error analysis."""
    cfg = settings or get_settings()
    cfg.ensure_directories()

    # Ensure training split (`data/demo/`) and held-out eval split (`data/benchmark/`) exist
    train_incidents, _, _ = load_demo_datasets(cfg, auto_seed=True)
    train_ids = {i.incident_id for i in train_incidents}

    generate_benchmark_dataset(cfg, seed=seed)
    eval_incidents, eval_logs, eval_metrics_df = load_benchmark_dataset(cfg, auto_generate=True)
    logs_by_inc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for lg in eval_logs:
        logs_by_inc[lg["incident_id"]].append(lg)

    # Fit ML classifier STRICTLY on train split (`data/demo/`)
    ml_clf = RootCauseMLClassifier(settings=cfg)
    ml_clf.fit_from_synthetic_corpus()

    # Build leak-free retrieval corpus (excludes `incident_record` entries)
    retriever, doc_rc_map = _build_leak_free_retriever(cfg)
    leakage_audit = audit_benchmark_leakage(
        eval_incidents=eval_incidents,
        train_incident_ids=train_ids,
        indexed_chunks=retriever.chunks,
    )

    llm_status = inspect_llm_configuration(cfg)

    # ------------------------------------------------------------------
    # PART A: 5-Way RAG Retrieval Ablation on all 54 held-out incidents
    # ------------------------------------------------------------------
    rag_ablation_methods: list[dict[str, Any]] = []
    for spec in ABLATION_CONFIGS:
        recalls, mrrs, ctx_precs, ctx_recs, lats = [], [], [], [], []
        for inc in eval_incidents:
            inc_logs = logs_by_inc.get(inc["incident_id"], [])
            q = inc["description"] + (" " + " ".join(l["message"] for l in inc_logs[:2]) if inc_logs else "")
            t0 = time.perf_counter()
            hits = retriever.search(
                query=q,
                top_k=5,
                strict_filter=False,
                deduplicate_docs=True,
                retrieval_mode=spec["retrieval_mode"],
                use_reranking=spec["use_reranking"],
                use_query_rewriting=spec["use_query_rewriting"],
            )
            lats.append((time.perf_counter() - t0) * 1000.0)
            ret_ids = [h.doc_id for h in hits]
            ret_rcs = [doc_rc_map.get(d, "") for d in ret_ids]
            recalls.append(compute_recall_at_k(ret_ids, inc["expected_doc_ids"], k=5))
            mrrs.append(compute_mrr_at_k(ret_ids, inc["expected_doc_ids"], k=5))
            ctx_precs.append(
                compute_context_precision_at_k(
                    ret_ids,
                    inc["expected_doc_ids"],
                    retrieved_rc_keys=ret_rcs,
                    ground_truth_rc=inc["ground_truth_root_cause"],
                    k=5,
                )
            )
            ctx_recs.append(compute_context_recall_at_k(ret_ids, inc["expected_doc_ids"], k=5))

        rag_ablation_methods.append(
            {
                "name": spec["name"],
                "label": spec["label"],
                "recall_at_5": round(statistics.mean(recalls), 4),
                "mrr_at_5": round(statistics.mean(mrrs), 4),
                "context_precision_at_5": round(statistics.mean(ctx_precs), 4),
                "context_recall_at_5": round(statistics.mean(ctx_recs), 4),
                "p50_latency_ms": round(statistics.median(lats), 2),
                "p95_latency_ms": round(_percentile(lats, 0.95), 2),
            }
        )

    # ------------------------------------------------------------------
    # PART B: Full Diagnosis Ablation & Error Analysis (54 incidents)
    # ------------------------------------------------------------------
    per_incident: list[dict[str, Any]] = []
    incorrect_predictions: list[dict[str, Any]] = []
    misleading_docs_log: list[dict[str, Any]] = []
    missing_evidence_log: list[dict[str, Any]] = []
    failed_tool_calls: list[dict[str, Any]] = []
    ragas_samples: list[dict[str, Any]] = []

    latencies_ms: list[float] = []
    ml_top1 = ml_top3 = rule_top1 = rule_top3 = hyb_top1 = hyb_top3 = 0
    rec5_list, mrr5_list, cp5_list, cr5_list = [], [], [], []
    faith_proxies, rel_proxies = [], []

    diff_buckets: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    rc_buckets: dict[str, list[tuple[bool, bool]]] = defaultdict(list)

    for inc in eval_incidents:
        inc_id = inc["incident_id"]
        gt = inc["ground_truth_root_cause"]
        inc_logs = logs_by_inc.get(inc_id, [])
        inc_df = eval_metrics_df[eval_metrics_df["incident_id"] == inc_id]
        t0 = time.perf_counter()
        tool_errors: list[str] = []

        try:
            _, anomaly_summary = detect_metric_anomalies(inc_df, random_state=cfg.random_seed)
            ml_pred, ml_probs = ml_clf.predict_probabilities(anomaly_summary)

            err_patterns = [l["message"] for l in inc_logs if l.get("message")]
            rule_scores = compute_rule_based_scores(
                incident_description=inc["description"],
                error_patterns=err_patterns,
                stack_traces=[],
                anomaly_summary=anomaly_summary,
            )

            q = inc["description"] + (" " + " ".join(err_patterns[:2]) if err_patterns else "")
            retrieved = retriever.search(
                query=q,
                top_k=5,
                strict_filter=False,
                deduplicate_docs=True,
                retrieval_mode="hybrid",
                use_reranking=cfg.enable_reranking,
                use_query_rewriting=cfg.enable_query_rewriting,
            )

            # RAG doc-based vote
            rag_scores: dict[str, float] = {k: 0.0 for k in ROOT_CAUSE_CATALOG}
            for rank, ch in enumerate(retrieved, start=1):
                rc = doc_rc_map.get(ch.doc_id)
                if rc in rag_scores:
                    rag_scores[rc] += 1.0 / rank
            rtot = sum(rag_scores.values())
            if rtot > 0:
                rag_scores = {k: v / rtot for k, v in rag_scores.items()}

            # Combine ML + Rules + RAG
            combined = {
                k: round(0.42 * ml_probs.get(k, 0.0) + 0.38 * rule_scores.get(k, 0.0) + 0.20 * rag_scores.get(k, 0.0), 4)
                for k in ROOT_CAUSE_CATALOG
            }
            ml_ranked = [k for k, _ in sorted(ml_probs.items(), key=lambda kv: kv[1], reverse=True)][:3]
            rule_ranked = [k for k, _ in sorted(rule_scores.items(), key=lambda kv: kv[1], reverse=True)][:3]
            hyb_ranked = [k for k, _ in sorted(combined.items(), key=lambda kv: kv[1], reverse=True)][:3]

            elapsed = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed)

            ret_ids = [c.doc_id for c in retrieved]
            ret_rcs = [doc_rc_map.get(d, "") for d in ret_ids]
            r5 = compute_recall_at_k(ret_ids, inc["expected_doc_ids"], k=5)
            m5 = compute_mrr_at_k(ret_ids, inc["expected_doc_ids"], k=5)
            cp5 = compute_context_precision_at_k(ret_ids, inc["expected_doc_ids"], ret_rcs, gt, k=5)
            cr5 = compute_context_recall_at_k(ret_ids, inc["expected_doc_ids"], k=5)
            rec5_list.append(r5)
            mrr5_list.append(m5)
            cp5_list.append(cp5)
            cr5_list.append(cr5)

            answer_text = (
                f"Root cause: {ROOT_CAUSE_CATALOG[hyb_ranked[0]]}. "
                f"Evidence from {', '.join(ret_ids[:2])}: {inc['description']}"
            )
            ctxs = [c.text for c in retrieved]
            proxies = compute_lexical_grounding_proxies(inc["description"], answer_text, ctxs)
            faith_proxies.append(proxies["faithfulness_lexical_proxy"])
            rel_proxies.append(proxies["answer_relevance_lexical_proxy"])
            ragas_samples.append(
                {
                    "question": inc["description"],
                    "answer": answer_text,
                    "contexts": ctxs,
                    "ground_truth": ROOT_CAUSE_CATALOG[gt],
                }
            )

            m_ok1, m_ok3 = (ml_ranked[0] == gt), (gt in ml_ranked)
            r_ok1, r_ok3 = (rule_ranked[0] == gt), (gt in rule_ranked)
            h_ok1, h_ok3 = (hyb_ranked[0] == gt), (gt in hyb_ranked)

            ml_top1 += int(m_ok1)
            ml_top3 += int(m_ok3)
            rule_top1 += int(r_ok1)
            rule_top3 += int(r_ok3)
            hyb_top1 += int(h_ok1)
            hyb_top3 += int(h_ok3)

            diff_key = f"{inc['origin'].split('_')[0]}:{inc['difficulty']}"
            diff_buckets[diff_key].append((h_ok1, h_ok3))
            rc_buckets[gt].append((h_ok1, h_ok3))

            # Track error analysis categories
            if not h_ok1:
                incorrect_predictions.append(
                    {
                        "incident_id": inc_id,
                        "origin": inc["origin"],
                        "difficulty": inc["difficulty"],
                        "ground_truth": gt,
                        "predicted_top1": hyb_ranked[0],
                        "predicted_top3": hyb_ranked,
                        "ml_top1": ml_pred,
                        "rule_top1": rule_ranked[0],
                        "in_top3": h_ok3,
                        "reason": (
                            "Missing application logs" if not inc_logs else "Conflicting/ambiguous signal across ML, rules, and retrieval"
                        ),
                    }
                )

            if retrieved and doc_rc_map.get(retrieved[0].doc_id) != gt:
                misleading_docs_log.append(
                    {
                        "incident_id": inc_id,
                        "ground_truth": gt,
                        "top1_retrieved_doc": retrieved[0].doc_id,
                        "top1_doc_root_cause": doc_rc_map.get(retrieved[0].doc_id),
                        "expected_docs": inc["expected_doc_ids"],
                    }
                )

            if not inc_logs or anomaly_summary.total_points == 0 or r5 < 1.0:
                missing_evidence_log.append(
                    {
                        "incident_id": inc_id,
                        "missing_logs": not bool(inc_logs),
                        "missing_metrics": anomaly_summary.total_points == 0,
                        "missing_expected_docs": [d for d in inc["expected_doc_ids"] if d not in ret_ids],
                    }
                )

            per_incident.append(
                {
                    "incident_id": inc_id,
                    "origin": inc["origin"],
                    "difficulty": inc["difficulty"],
                    "ground_truth": gt,
                    "hybrid_top1": hyb_ranked[0],
                    "hybrid_top3": hyb_ranked,
                    "ml_top1": ml_pred,
                    "rule_top1": rule_ranked[0],
                    "top1_correct": h_ok1,
                    "top3_correct": h_ok3,
                    "recall_at_5": round(r5, 4),
                    "mrr_at_5": round(m5, 4),
                    "context_precision_at_5": cp5,
                    "context_recall_at_5": cr5,
                    "latency_ms": round(elapsed, 2),
                    "tool_errors": tool_errors,
                }
            )
        except Exception as exc:
            failed_tool_calls.append({"incident_id": inc_id, "error": f"{type(exc).__name__}: {exc}"})

    n_eval = max(1, len(per_incident))
    diagnosis_ablation = [
        {
            "method": "ML-Only (RF)",
            "top1_accuracy": round(ml_top1 / n_eval, 4),
            "top3_accuracy": round(ml_top3 / n_eval, 4),
        },
        {
            "method": "Rules-Only",
            "top1_accuracy": round(rule_top1 / n_eval, 4),
            "top3_accuracy": round(rule_top3 / n_eval, 4),
        },
        {
            "method": "Hybrid Full",
            "top1_accuracy": round(hyb_top1 / n_eval, 4),
            "top3_accuracy": round(hyb_top3 / n_eval, 4),
        },
    ]

    difficulty_stats = {
        k: {
            "count": len(vals),
            "top1_accuracy": round(sum(1 for a, _ in vals if a) / len(vals), 4),
            "top3_accuracy": round(sum(1 for _, b in vals if b) / len(vals), 4),
        }
        for k, vals in sorted(diff_buckets.items())
    }
    per_rc_stats = {
        k: {
            "count": len(vals),
            "top1_accuracy": round(sum(1 for a, _ in vals if a) / len(vals), 4),
            "top3_accuracy": round(sum(1 for _, b in vals if b) / len(vals), 4),
        }
        for k, vals in sorted(rc_buckets.items())
    }

    ragas_result = try_evaluate_with_ragas(ragas_samples[:20], cfg)

    charts: list[str] = []
    if write_artifacts:
        charts = _generate_charts(
            charts_dir=cfg.artifacts_dir / "charts",
            rag_methods=rag_ablation_methods,
            diagnosis_ablation=diagnosis_ablation,
            difficulty_stats=difficulty_stats,
            per_rc_stats=per_rc_stats,
        )

    result: dict[str, Any] = {
        "benchmark_name": "SentinelAI Day 4 Held-Out 54-Incident Benchmark",
        "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "incidents_total": len(eval_incidents),
        "incidents_evaluated": len(per_incident),
        "train_split_size": len(train_incidents),
        "indexed_corpus_chunks": len(retriever.chunks),
        "embedder_backend": retriever.vector_store.embedder.name,
        "reranker_backend": retriever.reranker.name,
        "leakage_audit": leakage_audit,
        "metrics": {
            "top1_root_cause_accuracy": round(hyb_top1 / n_eval, 4),
            "top3_root_cause_accuracy": round(hyb_top3 / n_eval, 4),
            "retrieval_recall_at_5": round(statistics.mean(rec5_list), 4),
            "mrr_at_5": round(statistics.mean(mrr5_list), 4),
            "context_precision_at_5": round(statistics.mean(cp5_list), 4),
            "context_recall_at_5": round(statistics.mean(cr5_list), 4),
            "p50_latency_ms": round(statistics.median(latencies_ms), 2),
            "p95_latency_ms": round(_percentile(latencies_ms, 0.95), 2),
            "ragas_faithfulness": ragas_result["faithfulness"],
            "ragas_answer_relevance": ragas_result["answer_relevance"],
            "ragas_status": ragas_result["status"],
            "faithfulness_lexical_proxy_NOT_RAGAS": round(statistics.mean(faith_proxies), 4),
            "answer_relevance_lexical_proxy_NOT_RAGAS": round(statistics.mean(rel_proxies), 4),
            "api_cost_per_investigation_usd": (
                "N/A ($0.00 - deterministic local mode, no LLM API calls)"
                if not llm_status.is_llm_configured
                else "Requires provider token usage billing integration"
            ),
        },
        "rag_ablation": rag_ablation_methods,
        "diagnosis_ablation": diagnosis_ablation,
        "difficulty_breakdown": difficulty_stats,
        "per_root_cause": per_rc_stats,
        "error_analysis": {
            "incorrect_top1_count": len(incorrect_predictions),
            "misleading_top1_docs_count": len(misleading_docs_log),
            "missing_evidence_count": len(missing_evidence_log),
            "failed_tool_calls_count": len(failed_tool_calls),
            "incorrect_predictions": incorrect_predictions,
            "misleading_docs": misleading_docs_log,
            "missing_evidence": missing_evidence_log,
            "failed_tool_calls": failed_tool_calls,
        },
        "charts": charts,
        "per_incident": per_incident,
    }

    if write_artifacts:
        _write_benchmark_artifacts(cfg, result)

    return result


def _write_benchmark_artifacts(cfg: Settings, result: dict[str, Any]) -> None:
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    (cfg.artifacts_dir / "benchmark_results_54.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    m = result["metrics"]
    la = result["leakage_audit"]
    rag_rows = [
        f"| {r['label']} | {r['recall_at_5']:.4f} | {r['mrr_at_5']:.4f} | "
        f"{r['context_precision_at_5']:.4f} | {r['context_recall_at_5']:.4f} | "
        f"{r['p50_latency_ms']:.2f} | {r['p95_latency_ms']:.2f} |"
        for r in result["rag_ablation"]
    ]
    diag_rows = [
        f"| {d['method']} | {d['top1_accuracy']:.2%} | {d['top3_accuracy']:.2%} |"
        for d in result["diagnosis_ablation"]
    ]
    diff_rows = [
        f"| `{k}` | {v['count']} | {v['top1_accuracy']:.2%} | {v['top3_accuracy']:.2%} |"
        for k, v in result["difficulty_breakdown"].items()
    ]

    report_md = f"""# SentinelAI Day 4 — 54-Incident Held-Out Benchmark Report

- **Evaluated At:** {result['evaluated_at']} (seed={result['seed']})
- **Train Split:** `{result['train_split_size']}` incidents (`data/demo/`)
- **Evaluation Holdout:** `{result['incidents_evaluated']} / {result['incidents_total']}` incidents (`36` controlled synthetic + `18` public-postmortem-inspired paraphrased scenarios)
- **Indexed Retrieval Corpus:** `{result['indexed_corpus_chunks']}` chunks (excludes held-out `incident_record` entries)
- **Embedder / Reranker:** `{result['embedder_backend']}` / `{result['reranker_backend']}`
- **Leakage Audit Passed:** `{la['passed']}` (violations=`{la['leakage_violations']}`, max Jaccard=`{la['max_description_chunk_jaccard']}`)

## Core Metrics

| Metric | Value |
| --- | --- |
| Top-1 Root-Cause Accuracy | {m['top1_root_cause_accuracy']:.2%} |
| Top-3 Root-Cause Accuracy | {m['top3_root_cause_accuracy']:.2%} |
| Retrieval Recall@5 | {m['retrieval_recall_at_5']:.4f} |
| MRR@5 | {m['mrr_at_5']:.4f} |
| Context Precision@5 | {m['context_precision_at_5']:.4f} |
| Context Recall@5 | {m['context_recall_at_5']:.4f} |
| P50 Latency | {m['p50_latency_ms']:.2f} ms |
| P95 Latency | {m['p95_latency_ms']:.2f} ms |
| Ragas Faithfulness | {m['ragas_faithfulness']} (`{m['ragas_status']}`) |
| Ragas Answer Relevance | {m['ragas_answer_relevance']} (`{m['ragas_status']}`) |
| Lexical Grounding Proxy (NOT Ragas) | {m['faithfulness_lexical_proxy_NOT_RAGAS']:.4f} |
| Lexical Relevance Proxy (NOT Ragas) | {m['answer_relevance_lexical_proxy_NOT_RAGAS']:.4f} |
| API Cost / Investigation | {m['api_cost_per_investigation_usd']} |

## 5-Way RAG Ablation (54 Held-Out Incidents)

| Method | Recall@5 | MRR@5 | Context Precision@5 | Context Recall@5 | P50 (ms) | P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(rag_rows)}

## Diagnosis Ablation (Train=`data/demo/`, Eval=`data/benchmark/`)

| Method | Top-1 Accuracy | Top-3 Accuracy |
| --- | --- | --- |
{chr(10).join(diag_rows)}

## Breakdown by Origin & Difficulty

| Bucket | Count | Top-1 Accuracy | Top-3 Accuracy |
| --- | --- | --- | --- |
{chr(10).join(diff_rows)}

## Charts
- `artifacts/charts/rag_ablation_54.png`
- `artifacts/charts/diagnosis_ablation_54.png`
- `artifacts/charts/per_root_cause_accuracy_54.png`
"""
    (cfg.artifacts_dir / "benchmark_report_54.md").write_text(report_md, encoding="utf-8")

    ea = result["error_analysis"]
    inc_err_rows = [
        f"| {e['incident_id']} | `{e['difficulty']}` | `{e['ground_truth']}` | `{e['predicted_top1']}` | "
        f"`{e['ml_top1']}` | `{e['rule_top1']}` | {e['in_top3']} | {e['reason']} |"
        for e in ea["incorrect_predictions"]
    ] or ["| None | - | - | - | - | - | - | Zero Top-1 errors |"]

    mis_rows = [
        f"| {e['incident_id']} | `{e['ground_truth']}` | `{e['top1_retrieved_doc']}` (`{e['top1_doc_root_cause']}`) | `{e['expected_docs']}` |"
        for e in ea["misleading_docs"]
    ] or ["| None | - | - | - |"]

    miss_rows = [
        f"| {e['incident_id']} | {e['missing_logs']} | {e['missing_metrics']} | `{e['missing_expected_docs']}` |"
        for e in ea["missing_evidence"]
    ] or ["| None | - | - | - |"]

    err_md = f"""# SentinelAI Day 4 — Error Analysis (54 Held-Out Incidents)

- **Incorrect Top-1 Predictions:** {ea['incorrect_top1_count']}
- **Misleading Top-1 Retrieved Documents:** {ea['misleading_top1_docs_count']}
- **Incidents with Missing Evidence:** {ea['missing_evidence_count']}
- **Failed Agent Tool Calls:** {ea['failed_tool_calls_count']}

## Incorrect Top-1 Predictions

| Incident ID | Difficulty | Ground Truth | Hybrid Top-1 | ML Top-1 | Rules Top-1 | In Top-3? | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(inc_err_rows)}

## Misleading Top-1 Retrieved Documents

| Incident ID | Ground Truth | Top-1 Retrieved Doc (RC) | Expected Docs |
| --- | --- | --- | --- |
{chr(10).join(mis_rows)}

## Missing Evidence Cases

| Incident ID | Missing Logs | Missing Metrics | Missing Expected Docs in Top-5 |
| --- | --- | --- | --- |
{chr(10).join(miss_rows)}
"""
    (cfg.artifacts_dir / "benchmark_error_analysis.md").write_text(err_md, encoding="utf-8")
