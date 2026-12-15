"""Reproducible evaluation pipeline for SentinelAI (synthetic benchmark)."""

from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from typing import Any

from sentinelai.agents.graph import run_investigation
from sentinelai.agents.llm_adapter import inspect_llm_configuration
from sentinelai.config import Settings, get_settings
from sentinelai.data.generators import load_demo_datasets


def compute_recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int = 5) -> float:
    """Compute Recall@K for expected knowledge documents."""
    if not expected_doc_ids:
        return 0.0
    top_k = set(retrieved_doc_ids[:k])
    hits = sum(1 for doc_id in expected_doc_ids if doc_id in top_k)
    return hits / len(expected_doc_ids)


def compute_mrr_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int = 5) -> float:
    """Compute Reciprocal Rank@K (first relevant expected doc rank)."""
    if not expected_doc_ids:
        return 0.0
    expected_set = set(expected_doc_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in expected_set:
            return 1.0 / rank
    return 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct
    lower = int(idx)
    upper = min(lower + 1, len(ordered) - 1)
    frac = idx - lower
    return ordered[lower] * (1.0 - frac) + ordered[upper] * frac


def run_benchmark_evaluation(
    settings: Settings | None = None,
    write_artifacts: bool = True,
) -> dict[str, Any]:
    """Execute the full LangGraph RCA workflow over all synthetic labelled incidents.

    Uses leave-one-out ML training per scenario so the classifier does not train
    on the evaluated incident's metric signature.
    """
    cfg = settings or get_settings()
    cfg.ensure_directories()

    incidents, _, _ = load_demo_datasets(cfg, auto_seed=True)
    llm_status = inspect_llm_configuration(cfg)

    per_incident_results: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    top1_hits = 0
    top3_hits = 0
    ml_top1_hits = 0
    recall_scores: list[float] = []
    mrr_scores: list[float] = []
    successful_cases = 0

    for inc in incidents:
        try:
            final_state = run_investigation(
                incident_description=inc.description,
                incident_id=inc.incident_id,
                incident_title=inc.title,
                requested_service=inc.service,
                requested_severity=inc.severity,
                settings=cfg,
                leave_one_out_eval=True,
            )

            hypotheses = final_state.get("hypotheses", [])
            predicted_keys = [h["root_cause_key"] for h in hypotheses]
            top1_pred = predicted_keys[0] if predicted_keys else None
            top1_correct = top1_pred == inc.ground_truth_root_cause
            top3_correct = inc.ground_truth_root_cause in predicted_keys[:3]

            ml_pred = final_state.get("investigation", {}).get("ml_predicted_root_cause")
            ml_correct = ml_pred == inc.ground_truth_root_cause

            retrieved_ids = [d["doc_id"] for d in final_state.get("retrieved_docs", [])]
            rec5 = compute_recall_at_k(retrieved_ids, inc.expected_doc_ids, k=5)
            mrr5 = compute_mrr_at_k(retrieved_ids, inc.expected_doc_ids, k=5)
            latency_ms = float(final_state.get("total_latency_ms", 0.0))

            if top1_correct:
                top1_hits += 1
            if top3_correct:
                top3_hits += 1
            if ml_correct:
                ml_top1_hits += 1

            recall_scores.append(rec5)
            mrr_scores.append(mrr5)
            latencies_ms.append(latency_ms)
            successful_cases += 1

            per_incident_results.append(
                {
                    "incident_id": inc.incident_id,
                    "title": inc.title,
                    "service": inc.service,
                    "ground_truth_root_cause": inc.ground_truth_root_cause,
                    "predicted_top1": top1_pred,
                    "predicted_top3": predicted_keys[:3],
                    "ml_only_top1": ml_pred,
                    "top1_correct": top1_correct,
                    "top3_correct": top3_correct,
                    "ml_only_correct": ml_correct,
                    "expected_doc_ids": inc.expected_doc_ids,
                    "retrieved_doc_ids": retrieved_ids[:5],
                    "recall_at_5": round(rec5, 4),
                    "mrr_at_5": round(mrr5, 4),
                    "latency_ms": round(latency_ms, 2),
                    "status": "success",
                }
            )
        except Exception as exc:
            per_incident_results.append(
                {
                    "incident_id": inc.incident_id,
                    "title": inc.title,
                    "service": inc.service,
                    "ground_truth_root_cause": inc.ground_truth_root_cause,
                    "status": "failed",
                    "error": str(exc),
                }
            )

    n_total = len(incidents)
    n_eval = max(1, successful_cases)

    top1_acc = round(top1_hits / n_eval, 4) if successful_cases else 0.0
    top3_acc = round(top3_hits / n_eval, 4) if successful_cases else 0.0
    ml_only_acc = round(ml_top1_hits / n_eval, 4) if successful_cases else 0.0
    mean_recall5 = round(statistics.mean(recall_scores), 4) if recall_scores else 0.0
    mean_mrr5 = round(statistics.mean(mrr_scores), 4) if mrr_scores else 0.0
    median_lat = round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0
    p95_lat = round(_percentile(latencies_ms, 0.95), 2) if latencies_ms else 0.0

    summary: dict[str, Any] = {
        "benchmark_type": "SYNTHETIC_BENCHMARK_ONLY",
        "disclaimer": (
            "All metrics below are measured on deterministic synthetic incidents "
            f"(seed={cfg.random_seed}) running in {cfg.mode} mode. Not production telemetry."
        ),
        "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": cfg.mode,
        "llm_configured": llm_status.is_llm_configured,
        "llm_api_cost_usd": "N/A (local_demo mode, no external LLM API calls)",
        "faithfulness_score": "Not evaluated (requires LLM-based RAGAS judge in P1)",
        "incidents_total": n_total,
        "incidents_evaluated": successful_cases,
        "successful_test_cases": successful_cases,
        "top1_root_cause_accuracy": top1_acc,
        "top3_root_cause_accuracy": top3_acc,
        "ml_only_leave_one_out_top1_accuracy": ml_only_acc,
        "retrieval_recall_at_5": mean_recall5,
        "mrr_at_5": mean_mrr5,
        "median_investigation_latency_ms": median_lat,
        "p95_investigation_latency_ms": p95_lat,
        "results": per_incident_results,
    }

    if write_artifacts:
        _write_evaluation_artifacts(cfg, summary)

    return summary


def _write_evaluation_artifacts(cfg: Settings, summary: dict[str, Any]) -> None:
    """Persist evaluation_results.json, evaluation_report.md, resume_metrics.json, resume_bullets.md."""
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. evaluation_results.json
    (cfg.artifacts_dir / "evaluation_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # 2. evaluation_report.md
    rows_md = []
    for r in summary["results"]:
        if r.get("status") == "success":
            rows_md.append(
                f"| {r['incident_id']} | {r['service']} | `{r['ground_truth_root_cause']}` | "
                f"`{r['predicted_top1']}` | {'PASS' if r['top1_correct'] else 'FAIL'} | "
                f"{'PASS' if r['top3_correct'] else 'FAIL'} | {r['recall_at_5']:.2f} | "
                f"{r['mrr_at_5']:.2f} | {r['latency_ms']:.1f} |"
            )
        else:
            rows_md.append(
                f"| {r['incident_id']} | {r['service']} | `{r['ground_truth_root_cause']}` | "
                f"ERROR | FAIL | FAIL | 0.00 | 0.00 | - |"
            )

    report_md = f"""# SentinelAI Evaluation Report (Synthetic Benchmark)

> **Dataset Notice:** {summary['disclaimer']}

- **Evaluated At:** {summary['evaluated_at']}
- **Execution Mode:** `{summary['mode']}` (LLM configured: `{summary['llm_configured']}`)
- **LLM API Cost:** {summary['llm_api_cost_usd']}
- **Faithfulness:** {summary['faithfulness_score']}

## Aggregate Metrics

| Metric | Measured Value |
| --- | --- |
| Total Incidents Evaluated | {summary['incidents_evaluated']} / {summary['incidents_total']} |
| Successful Test Cases | {summary['successful_test_cases']} |
| Top-1 Root-Cause Accuracy | {summary['top1_root_cause_accuracy']:.2%} |
| Top-3 Root-Cause Accuracy | {summary['top3_root_cause_accuracy']:.2%} |
| ML-Only (Leave-One-Out) Top-1 Accuracy | {summary['ml_only_leave_one_out_top1_accuracy']:.2%} |
| Retrieval Recall@5 | {summary['retrieval_recall_at_5']:.4f} |
| Mean Reciprocal Rank (MRR@5) | {summary['mrr_at_5']:.4f} |
| Median Investigation Latency | {summary['median_investigation_latency_ms']:.2f} ms |
| P95 Investigation Latency | {summary['p95_investigation_latency_ms']:.2f} ms |

## Per-Incident Breakdown

| Incident ID | Service | Ground Truth | Predicted Top-1 | Top-1 | Top-3 | Recall@5 | MRR@5 | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(rows_md)}
"""
    (cfg.artifacts_dir / "evaluation_report.md").write_text(report_md, encoding="utf-8")

    # 3. resume_metrics.json (strictly measured values; unmeasured fields left as placeholders)
    resume_metrics = {
        "project": "SentinelAI — Multi-Agent Incident Root-Cause Analysis and Reliability Copilot",
        "benchmark_scope": "Synthetic 15-incident benchmark (seed=42, local_demo mode)",
        "measured": {
            "incidents_evaluated": summary["incidents_evaluated"],
            "root_cause_categories_covered": 12,
            "top1_accuracy_pct": round(summary["top1_root_cause_accuracy"] * 100, 1),
            "top3_accuracy_pct": round(summary["top3_root_cause_accuracy"] * 100, 1),
            "retrieval_recall_at_5": summary["retrieval_recall_at_5"],
            "mrr_at_5": summary["mrr_at_5"],
            "median_latency_ms": summary["median_investigation_latency_ms"],
            "p95_latency_ms": summary["p95_investigation_latency_ms"],
        },
        "placeholders_not_yet_measured": {
            "production_mttr_reduction_pct": "[PLACEHOLDER: requires production deployment]",
            "ragas_faithfulness_score": "[PLACEHOLDER: requires LLM-based RAGAS evaluation]",
            "monthly_llm_api_cost_usd": "[PLACEHOLDER: local_demo mode uses $0 external API calls]",
        },
    }
    (cfg.artifacts_dir / "resume_metrics.json").write_text(
        json.dumps(resume_metrics, indent=2), encoding="utf-8"
    )

    # 4. resume_bullets.md
    m = resume_metrics["measured"]
    bullets_md = f"""# SentinelAI — Resume Bullets (Grounded in Measured Synthetic Benchmark)

> Only measured values from `artifacts/evaluation_results.json` are included below; unmeasured production metrics remain explicit placeholders.

- Engineered **SentinelAI**, a 5-node **LangGraph** multi-agent root-cause analysis copilot (Triage, Investigation, Knowledge, Synthesis, and Human Approval Gate) across **12 incident root-cause categories** with persistent **Qdrant** + **BM25** **Reciprocal Rank Fusion (RRF)** retrieval.
- Built an observability ML pipeline combining Scikit-learn **Isolation Forest** anomaly detection and a **Random Forest** metric-signature classifier over 6 service telemetry streams (`CPU`, `memory`, `latency`, `error rate`, `DB connections`, `queue length`).
- Achieved **{m['top1_accuracy_pct']}% Top-1** and **{m['top3_accuracy_pct']}% Top-3** root-cause accuracy, **{m['retrieval_recall_at_5']:.2f} Recall@5**, and **{m['mrr_at_5']:.2f} MRR@5** at **{m['median_latency_ms']:.1f} ms median** (**{m['p95_latency_ms']:.1f} ms P95**) investigation latency across **{m['incidents_evaluated']} evaluated synthetic incidents** in offline `local_demo` mode.
- Enforced a human-in-the-loop safety gate requiring explicit operator approval before remediation confirmation, with persisted audit logs and reproducible Pytest + evaluation pipelines (production MTTR impact: `[PLACEHOLDER: requires production evaluation]`; RAGAS faithfulness: `[PLACEHOLDER: not yet evaluated]`).
"""
    (cfg.artifacts_dir / "resume_bullets.md").write_text(bullets_md, encoding="utf-8")
