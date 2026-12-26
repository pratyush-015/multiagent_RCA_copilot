"""SentinelAI — Multi-Agent Incident Root-Cause Analysis and Reliability Copilot."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from sentinelai.agents.graph import resume_investigation, run_investigation
from sentinelai.agents.knowledge import get_shared_retriever
from sentinelai.agents.llm_adapter import inspect_llm_configuration
from sentinelai.agents.persistence import (
    get_conversation_history,
    list_investigation_history,
    load_investigation_by_thread,
)
from sentinelai.agents.safety_gate import load_approval_history, record_approval_decision
from sentinelai.config import get_settings
from sentinelai.data.generators import load_demo_datasets, load_knowledge_documents
from sentinelai.evaluation.metrics import run_benchmark_evaluation
from sentinelai.evaluation.rag_ablation import run_rag_ablation
from sentinelai.ml.anomaly_detection import detect_metric_anomalies
from sentinelai.schemas import ROOT_CAUSE_CATALOG, TelemetrySource
from sentinelai.telemetry.correlation import (
    compute_service_performance_from_telemetry,
    correlate_traces_and_logs,
    reconstruct_incident_timeline,
)
from sentinelai.telemetry.fault_injector import (
    FAULT_SCENARIOS,
    clear_all_faults,
    load_fault_events,
    trigger_fault_scenario,
)
from sentinelai.telemetry.otel_traces import JaegerTraceAdapter, ingest_live_traces
from sentinelai.telemetry.prometheus_adapter import PrometheusClient
from sentinelai.tools.log_query import query_logs
from sentinelai.tools.metrics_query import query_metrics

st.set_page_config(
    page_title="SentinelAI | Multi-Agent RCA Copilot",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0B1120;
        color: #E5E7EB;
    }
    .sentinel-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .sentinel-card-accent {
        background: #111827;
        border: 1px solid #1E3A5F;
        border-left: 4px solid #38BDF8;
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .badge {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        margin-right: 6px;
        font-family: monospace;
    }
    .badge-crit { background: #450A0A; color: #FCA5A5; border: 1px solid #991B1B; }
    .badge-high { background: #431407; color: #FDBA74; border: 1px solid #9A3412; }
    .badge-med  { background: #422006; color: #FDE047; border: 1px solid #854D0E; }
    .badge-low  { background: #052E16; color: #86EFAC; border: 1px solid #166534; }
    .badge-info { background: #0C4A6E; color: #7DD3FC; border: 1px solid #0369A1; }
    .ref-pill {
        display: inline-block;
        background: #1E293B;
        color: #38BDF8;
        border: 1px solid #334155;
        border-radius: 6px;
        padding: 2px 8px;
        margin: 2px 4px 2px 0;
        font-size: 12px;
        font-family: monospace;
    }
    .synthetic-banner {
        background: #172554;
        border: 1px solid #1D4ED8;
        color: #BFDBFE;
        padding: 8px 14px;
        border-radius: 8px;
        font-size: 13px;
        margin-bottom: 14px;
    }
    .live-banner {
        background: #064E3B;
        border: 1px solid #10B981;
        color: #D1FAE5;
        padding: 8px 14px;
        border-radius: 8px;
        font-size: 13px;
        margin-bottom: 14px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Initializing local Qdrant & hybrid RAG index...")
def _warm_resources():
    settings = get_settings()
    incidents, logs, metrics_df = load_demo_datasets(settings=settings, auto_seed=True)
    docs = load_knowledge_documents(settings=settings, auto_seed=True)
    retriever = get_shared_retriever(settings=settings)
    return settings, incidents, logs, metrics_df, docs, retriever


def _severity_badge(sev: str) -> str:
    cls = {
        "CRITICAL": "badge-crit",
        "HIGH": "badge-high",
        "MEDIUM": "badge-med",
        "LOW": "badge-low",
    }.get(sev.upper(), "badge-info")
    return f'<span class="badge {cls}">{sev}</span>'


def _render_metric_charts(df: pd.DataFrame, title_prefix: str) -> None:
    if df.empty:
        st.info("No metric time-series points available for this selection.")
        return

    enriched, summary = detect_metric_anomalies(df)
    anom = enriched[enriched["is_anomaly"]]

    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=(
            "CPU Utilization (%)",
            "Memory Utilization (%)",
            "Request Latency (ms)",
            "HTTP Error Rate (%)",
            "DB Connection Utilization (%)",
            "Queue Length",
        ),
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    series_specs = [
        ("cpu_utilization", "#38BDF8", 1, 1),
        ("memory_utilization", "#A78BFA", 1, 2),
        ("request_latency_ms", "#F59E0B", 2, 1),
        ("http_error_rate", "#F43F5E", 2, 2),
        ("db_connection_utilization", "#34D399", 3, 1),
        ("queue_length", "#FB7185", 3, 2),
    ]

    for col, color, r, c in series_specs:
        fig.add_trace(
            go.Scatter(
                x=enriched["timestamp"],
                y=enriched[col],
                mode="lines",
                name=col,
                line=dict(color=color, width=2),
                showlegend=False,
            ),
            row=r,
            col=c,
        )
        if not anom.empty:
            fig.add_trace(
                go.Scatter(
                    x=anom["timestamp"],
                    y=anom[col],
                    mode="markers",
                    name="IsolationForest Anomaly",
                    marker=dict(color="#EF4444", size=7, symbol="diamond"),
                    showlegend=(r == 1 and c == 1),
                ),
                row=r,
                col=c,
            )

    fig.update_layout(
        height=740,
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#111827",
        title_text=f"{title_prefix} — Telemetry & Isolation Forest Anomalies ({summary.anomalous_points}/{summary.total_points} flagged)",
        margin=dict(l=30, r=20, t=60, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)


def _load_eval_results(settings) -> dict[str, Any] | None:
    eval_path = settings.artifacts_dir / "evaluation_results.json"
    if not eval_path.exists():
        return None
    return json.loads(eval_path.read_text(encoding="utf-8"))


def main() -> None:
    settings, incidents, logs, metrics_df, docs, retriever = _warm_resources()
    llm_status = inspect_llm_configuration(settings)

    if "active_result" not in st.session_state:
        st.session_state["active_result"] = None
    if "investigated_ids" not in st.session_state:
        st.session_state["investigated_ids"] = []

    # Sidebar
    st.sidebar.markdown("## 🛡️ SentinelAI")
    st.sidebar.caption("Multi-Agent Incident RCA & Reliability Copilot")

    source_label = st.sidebar.radio(
        "Telemetry Source",
        ["Synthetic Demo (seed=42)", "Live OpenTelemetry Demo"],
        index=0 if settings.telemetry_source != "live_otel" else 1,
    )
    active_source: TelemetrySource = (
        "live_otel" if source_label == "Live OpenTelemetry Demo" else "synthetic"
    )
    source_badge = (
        '<span class="badge badge-low">SOURCE: LIVE OPENTELEMETRY</span>'
        if active_source == "live_otel"
        else '<span class="badge badge-info">SOURCE: SYNTHETIC DEMO</span>'
    )
    st.sidebar.markdown(
        f'<span class="badge badge-info">MODE: {llm_status.mode}</span>{source_badge}',
        unsafe_allow_html=True,
    )
    if active_source == "live_otel":
        prom_ok = PrometheusClient(settings.prometheus_url).is_available()
        jaeger_ok = JaegerTraceAdapter(settings.jaeger_url).is_available()
        st.sidebar.caption(
            f"Prometheus: `{'UP' if prom_ok else 'DOWN'}` | Jaeger: `{'UP' if jaeger_ok else 'DOWN'}`"
        )
    st.sidebar.caption(
        f"LLM: `{llm_status.provider}:{llm_status.model}` | Embedder: `{retriever.vector_store.embedder.name}`"
    )
    st.sidebar.caption(f"Reranker: `{retriever.reranker.name}`")

    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Incident Investigation",
            "Observability",
            "Knowledge Base",
            "Evaluation",
            "Human Approval",
        ],
        index=1,
    )

    active = st.session_state.get("active_result")
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Active Investigation")
    if active:
        top1 = (active.get("hypotheses") or [{}])[0]
        gate = active.get("safety_gate", {})
        st.sidebar.write(f"**ID:** `{active.get('incident_id')}`")
        st.sidebar.write(f"**Service:** `{active.get('triage', {}).get('affected_service')}`")
        st.sidebar.write(f"**Top RCA:** {top1.get('root_cause_label', 'N/A')}")
        st.sidebar.write(f"**Confidence:** {top1.get('confidence', 0.0):.0%}")
        st.sidebar.write(f"**Approval:** `{gate.get('approval_status', 'PENDING')}`")
    else:
        st.sidebar.info("No active investigation yet. Select an incident and click **Run Investigation**.")

    # Top disclaimer / source indicator banner
    if active_source == "live_otel":
        st.markdown(
            '<div class="live-banner">'
            "<strong>SOURCE INDICATOR — LIVE OPENTELEMETRY TELEMETRY:</strong> Querying live Prometheus metrics, "
            "OpenTelemetry distributed traces (Jaeger / OTLP JSONL), and live application logs from the "
            "OpenTelemetry Demo stack. Note: ML classifier & RAG runbooks remain grounded in local P0 knowledge."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="synthetic-banner">'
            "<strong>SOURCE INDICATOR — SYNTHETIC DEMO & LOCAL MODE:</strong> All preloaded telemetry, logs, and incidents are "
            "deterministic synthetic data (seed=42). Reasoning runs locally via LangGraph + Scikit-learn "
            "Isolation Forest & Random Forest + Qdrant/BM25 RRF without paid LLM API keys."
            "</div>",
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------
    # PAGE 1: OVERVIEW
    # ------------------------------------------------------------------
    if page == "Overview":
        st.title("Reliability & Incident Overview")
        approvals = load_approval_history(settings)

        _, global_anom_summary = detect_metric_anomalies(metrics_df)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Demo Incidents", len(incidents))
        c2.metric("Investigated (Session)", len(st.session_state["investigated_ids"]))
        c3.metric("Knowledge Documents", len(docs))
        c4.metric("Recorded Approvals", len(approvals))

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Root-Cause Categories", len(ROOT_CAUSE_CATALOG))
        c6.metric("Total Metric Points", len(metrics_df))
        c7.metric("IForest Flagged Anomalies", global_anom_summary.anomalous_points)
        c8.metric(
            "Active Investigation",
            active["incident_id"] if active else "Idle",
        )

        col_left, col_right = st.columns([1.2, 1.0])
        with col_left:
            st.subheader("Synthetic Root-Cause Distribution")
            rc_counts = (
                pd.DataFrame([i.model_dump() for i in incidents])["ground_truth_label"]
                .value_counts()
                .reset_index()
            )
            rc_counts.columns = ["Root Cause", "Scenarios"]
            fig = px.bar(
                rc_counts,
                x="Scenarios",
                y="Root Cause",
                orientation="h",
                color="Scenarios",
                color_continuous_scale="Blues",
                template="plotly_dark",
            )
            fig.update_layout(
                paper_bgcolor="#0B1120",
                plot_bgcolor="#111827",
                height=420,
                showlegend=False,
                margin=dict(l=10, r=10, t=20, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_right:
            st.subheader("Preloaded Incident Catalog (Synthetic)")
            table_df = pd.DataFrame(
                [
                    {
                        "ID": i.incident_id,
                        "Title": i.title,
                        "Service": i.service,
                        "Severity": i.severity,
                        "Ground Truth": i.ground_truth_label,
                    }
                    for i in incidents
                ]
            )
            st.dataframe(table_df, use_container_width=True, height=420)

    # ------------------------------------------------------------------
    # PAGE 2: INCIDENT INVESTIGATION
    # ------------------------------------------------------------------
    elif page == "Incident Investigation":
        st.title("Multi-Agent Incident Investigation")

        input_options = (
            ["Live OpenTelemetry Incident", "Preloaded Synthetic Incident", "Custom Incident Description"]
            if active_source == "live_otel"
            else ["Preloaded Synthetic Incident", "Custom Incident Description"]
        )
        mode_choice = st.radio(
            "Input Source",
            input_options,
            horizontal=True,
        )

        selected_incident = incidents[0]
        chosen_telemetry_source: TelemetrySource = active_source

        if mode_choice == "Live OpenTelemetry Incident":
            chosen_telemetry_source = "live_otel"
            prom_client = PrometheusClient(settings.prometheus_url)
            jaeger_client = JaegerTraceAdapter(settings.jaeger_url)
            discovered_svcs = sorted(
                set(prom_client.list_services()) | set(jaeger_client.list_services())
            )
            if not discovered_svcs:
                discovered_svcs = ["checkout", "payment", "cart", "ad", "product-catalog", "shipping", "frontend"]
            inc_id = st.text_input("Live Incident ID", value="INC-LIVE-001")
            inc_title = st.text_input("Incident Title", value="Live OpenTelemetry Demo Degradation")
            inc_desc = st.text_area(
                "Incident Description",
                value="Payment service failures and elevated checkout latency observed in OpenTelemetry Demo.",
                height=90,
            )
            c_l1, c_l2 = st.columns(2)
            req_service = c_l1.selectbox("Target OTel Service", ["Auto-detect"] + discovered_svcs)
            req_severity = c_l2.selectbox("Severity (optional)", ["Auto-detect", "CRITICAL", "HIGH", "MEDIUM", "LOW"])
            req_service = None if req_service == "Auto-detect" else req_service
            req_severity = None if req_severity == "Auto-detect" else req_severity
        elif mode_choice == "Preloaded Synthetic Incident":
            chosen_telemetry_source = "synthetic"
            options = {f"{inc.incident_id} — {inc.title} ({inc.service})": inc for inc in incidents}
            default_label = next(
                (lbl for lbl in options if "INC-DEMO-001" in lbl),
                next(iter(options)),
            )
            chosen_label = st.selectbox(
                "Select Synthetic Incident Scenario",
                list(options.keys()),
                index=list(options.keys()).index(default_label),
            )
            selected_incident = options[chosen_label]
            inc_id = selected_incident.incident_id
            inc_title = selected_incident.title
            inc_desc = st.text_area(
                "Incident Description",
                value=selected_incident.description,
                height=90,
            )
            req_service = selected_incident.service
            req_severity = selected_incident.severity
        else:
            inc_id = st.text_input("Custom Incident ID", value="INC-CUSTOM-001")
            inc_title = st.text_input("Incident Title", value="Custom Checkout Degradation")
            inc_desc = st.text_area(
                "Incident Description",
                value="Checkout service latency increased significantly at 14:05, with intermittent payment failures.",
                height=90,
            )
            c_s1, c_s2 = st.columns(2)
            all_services = sorted({i.service for i in incidents})
            req_service = c_s1.selectbox("Affected Service (optional)", ["Auto-detect"] + all_services)
            req_severity = c_s2.selectbox("Severity (optional)", ["Auto-detect", "CRITICAL", "HIGH", "MEDIUM", "LOW"])
            req_service = None if req_service == "Auto-detect" else req_service
            req_severity = None if req_severity == "Auto-detect" else req_severity

        if st.button("Run Investigation", type="primary", use_container_width=False):
            if not inc_desc.strip():
                st.error("Please enter a non-empty incident description.")
            else:
                with st.spinner("Executing multi-agent LangGraph workflow (with checkpointing & approval interrupt)..."):
                    result = run_investigation(
                        incident_description=inc_desc,
                        incident_id=inc_id,
                        incident_title=inc_title,
                        requested_service=req_service,  # type: ignore[arg-type]
                        requested_severity=req_severity,  # type: ignore[arg-type]
                        telemetry_source=chosen_telemetry_source,
                        enable_interrupt=True,
                        persist_history=True,
                        settings=settings,
                    )
                    st.session_state["active_result"] = result
                    if result["incident_id"] not in st.session_state["investigated_ids"]:
                        st.session_state["investigated_ids"].append(result["incident_id"])
                    active = result

        if active and active.get("security_warnings"):
            st.error(
                "Prompt-Injection Defense Triggered — Untrusted content quarantined:\n"
                + "\n".join(f"- {w}" for w in active["security_warnings"])
            )

        if active:
            triage = active.get("triage", {})
            inv = active.get("investigation", {})
            hyps = active.get("hypotheses", [])
            gate = active.get("safety_gate", {})
            trace = active.get("node_trace", [])

            st.subheader("1. LangGraph Workflow Execution Trace")
            cols = st.columns(len(trace) or 5)
            for idx, step in enumerate(trace):
                with cols[idx]:
                    status_icon = "✅" if step["status"] == "completed" else "⚠️"
                    st.markdown(
                        f'<div class="sentinel-card">'
                        f'<strong>{status_icon} {step["node"].upper()}</strong><br/>'
                        f'<span style="color:#9CA3AF;font-size:12px;">{step["duration_ms"]} ms</span><br/>'
                        f'<span style="font-size:12px;">{step["summary"]}</span>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Affected Service", triage.get("affected_service", "N/A"))
            m2.metric("Severity", triage.get("classified_severity", "N/A"))
            m3.metric("ML Model Top Prediction", str(inv.get("ml_predicted_root_cause", "N/A")))
            m4.metric("Total Latency", f"{active.get('total_latency_ms', 0.0):.1f} ms")

            st.subheader("2. Top Three Ranked Root-Cause Hypotheses")
            for h in hyps:
                refs_html = "".join(f'<span class="ref-pill">{r}</span>' for r in h.get("source_references", []))
                st.markdown(
                    f'<div class="sentinel-card-accent">'
                    f'<h4>#{h["rank"]}: {h["root_cause_label"]} '
                    f'<span class="badge badge-info">Confidence: {h["confidence"]:.0%}</span>'
                    f'<span class="badge badge-low">Source: {h["diagnosis_source"]}</span></h4>'
                    f'<p>{h["explanation"]}</p>'
                    f'<div><strong>Source References:</strong> {refs_html or "None"}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                with st.expander(f"Evidence & Remediation Details for #{h['rank']} {h['root_cause_label']}", expanded=(h["rank"] == 1)):
                    e_col1, e_col2 = st.columns(2)
                    with e_col1:
                        st.markdown("**Supporting Evidence**")
                        for item in h.get("supporting_evidence", []):
                            st.write(f"- {item}")
                        st.markdown("**Contradicting / Caveat Signals**")
                        contradicting = h.get("contradicting_evidence", [])
                        if contradicting:
                            for item in contradicting:
                                st.write(f"- {item}")
                        else:
                            st.write("- No contradicting metric or log signals detected.")
                    with e_col2:
                        st.markdown("**Recommended Remediation Steps**")
                        for step_idx, step_txt in enumerate(h.get("recommended_fix", []), start=1):
                            st.write(f"{step_idx}. {step_txt}")

            st.subheader("3. Safety Gate & Quick Human Approval")
            st.markdown(
                f"Telemetry Source: `{inv.get('telemetry_source', 'synthetic')}` | "
                f"Confidence Flag: `{gate.get('confidence_flag')}` | "
                f"Risk Level: `{gate.get('risk_level')}` | "
                f"Status: `{gate.get('approval_status')}`"
            )
            for chk in gate.get("safety_checks", []):
                st.caption(f"• {chk}")
            st.info("Go to **Human Approval** in the sidebar to approve or reject the proposed remediation.")

            if inv.get("correlated_traces") or inv.get("timeline_events"):
                with st.expander("4. Trace-to-Log Correlation & Reconstructed Timeline", expanded=False):
                    if inv.get("correlated_traces"):
                        st.markdown("**Correlated Traces & Logs**")
                        st.dataframe(pd.DataFrame(inv["correlated_traces"]), use_container_width=True)
                    if inv.get("timeline_events"):
                        st.markdown("**Reconstructed Incident Timeline**")
                        st.dataframe(pd.DataFrame(inv["timeline_events"]), use_container_width=True)

    # ------------------------------------------------------------------
    # PAGE 3: OBSERVABILITY
    # ------------------------------------------------------------------
    elif page == "Observability":
        st.title("Telemetry, Traces, Service Monitoring & Fault Injection")

        obs_tab1, obs_tab2 = st.tabs(["Telemetry & Timeline", "Fault Injection Lab (OTel Demo)"])

        with obs_tab1:
            if active_source == "live_otel":
                prom_client = PrometheusClient(settings.prometheus_url)
                jaeger_client = JaegerTraceAdapter(settings.jaeger_url)
                live_services = sorted(
                    set(prom_client.list_services()) | set(jaeger_client.list_services())
                )
                chosen_live_svc = st.selectbox(
                    "Filter Live OTel Service",
                    ["All Services"] + live_services,
                )
                svc_arg = None if chosen_live_svc == "All Services" else chosen_live_svc

                st.subheader("Service-Level Performance Monitoring (Live Prometheus)")
                perf_list = prom_client.query_service_performance()
                live_spans = ingest_live_traces(settings=settings, service=svc_arg, limit=80)
                sub_metrics = query_metrics(
                    incident_id="LIVE-OTEL",
                    service=svc_arg,
                    settings=settings,
                    telemetry_source="live_otel",
                )
                if not perf_list and (not sub_metrics.empty or live_spans):
                    perf_list = compute_service_performance_from_telemetry(
                        metrics_df=sub_metrics,
                        spans=live_spans,
                        telemetry_source="live_otel",
                    )
                if perf_list:
                    st.dataframe(pd.DataFrame([p.model_dump() for p in perf_list]), use_container_width=True)
                else:
                    st.info("No live service performance metrics detected yet. Start the OTel Demo via `python scripts/otel_demo.py up`.")

                _render_metric_charts(sub_metrics, f"Live OTel Telemetry ({chosen_live_svc})")

                st.subheader("OpenTelemetry Distributed Traces & Correlation")
                matched_logs = query_logs(
                    service=svc_arg,
                    settings=settings,
                    telemetry_source="live_otel",
                    limit=60,
                )
                correlated = correlate_traces_and_logs(live_spans, matched_logs)

                t_c1, t_c2 = st.columns(2)
                with t_c1:
                    st.markdown(f"**Recent Trace Spans ({len(live_spans)})**")
                    if live_spans:
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        "Trace ID": s.trace_id[:16],
                                        "Span ID": s.span_id[:12],
                                        "Service": s.service,
                                        "Operation": s.operation,
                                        "Duration (ms)": s.duration_ms,
                                        "Status": s.status_code,
                                        "Source": s.telemetry_source,
                                    }
                                    for s in live_spans[:40]
                                ]
                            ),
                            use_container_width=True,
                        )
                    else:
                        st.caption("No live spans ingested yet.")
                with t_c2:
                    st.markdown(f"**Trace-to-Log Correlations ({len(correlated)})**")
                    if correlated:
                        st.dataframe(
                            pd.DataFrame([c.model_dump() for c in correlated]),
                            use_container_width=True,
                        )
                    else:
                        st.caption("No correlated trace-log pairs found in current window.")

                st.subheader("Live Application Log Explorer")
                if matched_logs:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Ref ID": l.log_id,
                                    "Timestamp": l.timestamp,
                                    "Level": l.level,
                                    "Service": l.service,
                                    "Trace ID": (l.trace_id or "-")[:16],
                                    "Error Code": l.error_code or "-",
                                    "Message": l.message,
                                    "Source": l.telemetry_source,
                                }
                                for l in matched_logs
                            ]
                        ),
                        use_container_width=True,
                    )
                else:
                    st.caption("No live application logs found yet.")

                _, live_anom_summary = detect_metric_anomalies(sub_metrics)
                timeline = reconstruct_incident_timeline(
                    metrics_df=sub_metrics,
                    logs=matched_logs,
                    spans=live_spans,
                    anomaly_summary=live_anom_summary,
                    fault_events=load_fault_events(settings),
                    service=chosen_live_svc,
                    telemetry_source="live_otel",
                )
                st.subheader("Reconstructed Incident Timeline (Live)")
                if timeline:
                    st.dataframe(pd.DataFrame([e.model_dump() for e in timeline]), use_container_width=True)
                else:
                    st.caption("No live timeline events yet.")
            else:
                inc_options = [i.incident_id for i in incidents]
                default_id = active["incident_id"] if (active and active["incident_id"] in inc_options) else "INC-DEMO-001"
                chosen_inc_id = st.selectbox(
                    "Inspect Incident Telemetry",
                    inc_options,
                    index=inc_options.index(default_id),
                )
                chosen_inc = next(i for i in incidents if i.incident_id == chosen_inc_id)
                st.caption(f"**{chosen_inc.title}** — Service: `{chosen_inc.service}` | Started: `{chosen_inc.started_at}` (Source: synthetic)")

                sub_metrics = query_metrics(incident_id=chosen_inc_id, settings=settings, telemetry_source="synthetic")
                _render_metric_charts(sub_metrics, chosen_inc.title)

                st.subheader("Application Log Explorer")
                l_col1, l_col2 = st.columns([1, 2])
                selected_levels = l_col1.multiselect(
                    "Log Levels",
                    ["FATAL", "ERROR", "WARN", "INFO"],
                    default=["FATAL", "ERROR", "WARN", "INFO"],
                )
                kw_filter = l_col2.text_input("Filter Logs by Keyword", value="")
                matched_logs = query_logs(
                    incident_id=chosen_inc_id,
                    levels=tuple(selected_levels) if selected_levels else ("FATAL", "ERROR", "WARN", "INFO"),
                    keyword=kw_filter or None,
                    settings=settings,
                    telemetry_source="synthetic",
                )

                if matched_logs:
                    log_rows = [
                        {
                            "Ref ID": l.log_id,
                            "Timestamp": l.timestamp,
                            "Level": l.level,
                            "Service": l.service,
                            "Error Code": l.error_code or "-",
                            "Message": l.message,
                            "Source": l.telemetry_source,
                        }
                        for l in matched_logs
                    ]
                    st.dataframe(pd.DataFrame(log_rows), use_container_width=True)
                    for l in matched_logs:
                        if l.stack_trace:
                            with st.expander(f"Stack Trace — {l.log_id} ({l.error_code})"):
                                st.code(l.stack_trace, language="text")
                else:
                    st.warning("No logs matched the selected filters.")

                _, synth_anom = detect_metric_anomalies(sub_metrics)
                timeline = reconstruct_incident_timeline(
                    metrics_df=sub_metrics,
                    logs=matched_logs,
                    spans=[],
                    anomaly_summary=synth_anom,
                    fault_events=[],
                    service=chosen_inc.service,
                    telemetry_source="synthetic",
                )
                st.subheader("Reconstructed Incident Timeline (Synthetic)")
                st.table(pd.DataFrame([e.model_dump() for e in timeline]))

        with obs_tab2:
            st.subheader("OpenTelemetry Demo Fault Injection Scenarios")
            st.caption(
                "Modifies `infra/opentelemetry-demo/src/flagd/demo.flagd.json` live (and optional DB container pause) "
                "to trigger real CPU, latency, database, and service failure telemetry."
            )
            f_col1, f_col2 = st.columns([2, 1])
            scenario_keys = list(FAULT_SCENARIOS.keys())
            chosen_scenario = f_col1.selectbox(
                "Select Fault Scenario",
                scenario_keys,
                format_func=lambda k: f"{FAULT_SCENARIOS[k].category.upper()} — {FAULT_SCENARIOS[k].title}",
            )
            spec = FAULT_SCENARIOS[chosen_scenario]
            st.info(f"**Target Service:** `{spec.target_service}` | **Category:** `{spec.category}` — {spec.description}")

            fb1, fb2 = st.columns(2)
            if fb1.button("Trigger Fault Scenario", type="primary", use_container_width=True):
                rec = trigger_fault_scenario(chosen_scenario, settings=settings)
                st.success(f"Triggered `{rec.fault_id}` ({rec.mechanism}) at `{rec.triggered_at}`.")
            if fb2.button("Clear All Faults", use_container_width=True):
                reset_n = clear_all_faults(settings=settings)
                st.warning(f"Cleared active faults ({reset_n} flagd variant(s) reset to 'off').")

            fault_hist = load_fault_events(settings)
            if fault_hist:
                st.markdown("**Fault Injection History**")
                st.dataframe(pd.DataFrame([f.model_dump() for f in fault_hist]), use_container_width=True)

    # ------------------------------------------------------------------
    # PAGE 4: KNOWLEDGE BASE
    # ------------------------------------------------------------------
    elif page == "Knowledge Base":
        st.title("Hybrid RAG Knowledge Base (Qdrant + BM25 + RRF)")

        if active and active.get("retrieved_docs"):
            st.subheader(f"Retrieved Snippets for Active Investigation ({active['incident_id']})")
            for chunk in active["retrieved_docs"]:
                st.markdown(
                    f'<div class="sentinel-card">'
                    f'<strong>{chunk["doc_id"]}</strong> — {chunk["title"]} '
                    f'<span class="badge badge-info">{chunk["doc_type"]}</span>'
                    f'<span class="badge badge-low">service: {chunk["service"]}</span>'
                    f'<span class="badge badge-med">severity: {chunk["severity"]}</span><br/>'
                    f'<small>Source: <code>{chunk["source"]}</code> | '
                    f'RRF: <b>{chunk["rrf_score"]:.5f}</b> | '
                    f'Dense: <b>{chunk["dense_score"]:.4f}</b> (rank {chunk.get("dense_rank")}) | '
                    f'BM25: <b>{chunk["bm25_score"]:.4f}</b> (rank {chunk.get("bm25_rank")})</small>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.code(chunk["text"], language="markdown")

        st.subheader("Interactive Hybrid Search Explorer (Day 2 Advanced RAG)")
        s_col1, s_col2, s_col3 = st.columns([2, 1, 1])
        q_text = s_col1.text_input("Search Query", value="HikariPool checkout connection timeout latency")
        svc_filter = s_col2.selectbox("Service Filter", ["All"] + sorted({d.service for d in docs}))
        type_filter = s_col3.selectbox(
            "Document Type",
            ["All", "runbook", "historical_incident", "technical_doc", "log_pattern", "incident_record"],
        )
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        inc_type_filter = f_col1.selectbox(
            "Incident Type",
            ["All"] + sorted({d.incident_type for d in docs}),
        )
        date_from = f_col2.text_input("Date From (YYYY-MM-DD)", value="")
        date_to = f_col3.text_input("Date To (YYYY-MM-DD)", value="")
        r_opts = f_col4.container()
        use_rewrite = r_opts.checkbox("Query Rewriting", value=True)
        use_rerank = r_opts.checkbox("Reranking", value=True)
        if q_text.strip():
            has_strict = any(
                [svc_filter != "All", type_filter != "All", inc_type_filter != "All", date_from.strip(), date_to.strip()]
            )
            hits = retriever.search(
                query=q_text,
                top_k=5,
                service=None if svc_filter == "All" else svc_filter,
                doc_type=None if type_filter == "All" else type_filter,
                incident_type=None if inc_type_filter == "All" else inc_type_filter,
                date_from=date_from.strip() or None,
                date_to=date_to.strip() or None,
                strict_filter=has_strict,
                use_query_rewriting=use_rewrite,
                use_reranking=use_rerank,
            )
            if hits:
                for h in hits:
                    rr_txt = f", Rerank={h.rerank_score:.4f} ({h.reranker_backend})" if h.rerank_score is not None else ""
                    with st.expander(
                        f"{h.doc_id} | {h.title} (RRF={h.rrf_score:.5f}, Dense={h.dense_score:.3f}, BM25={h.bm25_score:.2f}{rr_txt})"
                    ):
                        st.caption(
                            f"Type: `{h.doc_type}` | Service: `{h.service}` | IncidentType: `{h.incident_type}` | "
                            f"Severity: `{h.severity}` | Date: `{h.doc_date}` | Source: `{h.source}`"
                        )
                        st.write(h.text)
            else:
                st.info("No documents matched the search and metadata filters.")

        st.subheader("Full Catalog: Runbooks, Postmortems, Tech Docs, Log Patterns & Incident Records")
        kb_df = pd.DataFrame(
            [
                {
                    "Doc ID": d.doc_id,
                    "Type": d.doc_type,
                    "Title": d.title,
                    "Service": d.service,
                    "Incident Type": d.incident_type,
                    "Date": d.doc_date,
                    "Severity": d.severity,
                    "Root Cause": d.root_cause_key,
                    "Source": d.source,
                }
                for d in docs
            ]
        )
        st.dataframe(kb_df, use_container_width=True)

    # ------------------------------------------------------------------
    # PAGE 5: EVALUATION
    # ------------------------------------------------------------------
    elif page == "Evaluation":
        st.title("Evaluation & Benchmark Metrics")
        st.warning(
            "All metrics reported here are measured from executing `scripts/run_eval.py` against "
            "the deterministic **synthetic** dataset. No production telemetry or paid LLM API is used."
        )

        if st.button("Re-run Evaluation Benchmark", type="primary"):
            with st.spinner("Running full LangGraph + ML + RAG evaluation across all 15 synthetic incidents..."):
                eval_data = run_benchmark_evaluation(settings=settings, write_artifacts=True)
        else:
            eval_data = _load_eval_results(settings)

        if not eval_data:
            st.info("No saved evaluation report found yet. Click **Re-run Evaluation Benchmark** or run `python scripts/run_eval.py`.")
        else:
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Top-1 Root-Cause Accuracy", f"{eval_data['top1_root_cause_accuracy']:.1%}")
            e2.metric("Top-3 Root-Cause Accuracy", f"{eval_data['top3_root_cause_accuracy']:.1%}")
            e3.metric("Retrieval Recall@5", f"{eval_data['retrieval_recall_at_5']:.4f}")
            e4.metric("MRR@5", f"{eval_data['mrr_at_5']:.4f}")

            e5, e6, e7, e8 = st.columns(4)
            e5.metric("Total Evaluated Incidents", f"{eval_data['incidents_evaluated']} / {eval_data['incidents_total']}")
            e6.metric("Successful Test Cases", eval_data["successful_test_cases"])
            e7.metric("Median Latency", f"{eval_data['median_investigation_latency_ms']:.1f} ms")
            e8.metric("P95 Latency", f"{eval_data['p95_investigation_latency_ms']:.1f} ms")

            st.caption(
                f"Evaluated at: `{eval_data['evaluated_at']}` | "
                f"ML-Only (Leave-One-Out) Top-1: `{eval_data['ml_only_leave_one_out_top1_accuracy']:.1%}` | "
                f"Faithfulness: `{eval_data['faithfulness_score']}` | "
                f"LLM API Cost: `{eval_data['llm_api_cost_usd']}`"
            )

            st.subheader("Per-Incident Evaluation Results (Synthetic Benchmark)")
            res_df = pd.DataFrame(eval_data["results"])
            st.dataframe(res_df, use_container_width=True)

        st.markdown("---")
        st.subheader("5-Way RAG Ablation Experiment (Day 2)")
        ablation_path = settings.artifacts_dir / "rag_ablation_results.json"
        if st.button("Run 5-Way RAG Ablation"):
            with st.spinner("Evaluating dense, BM25, hybrid RRF, reranking, and query rewriting..."):
                ablation_data = run_rag_ablation(settings=settings, force_reindex=False, write_artifacts=True)
        elif ablation_path.exists():
            ablation_data = json.loads(ablation_path.read_text(encoding="utf-8"))
        else:
            ablation_data = None

        if ablation_data:
            st.caption(
                f"Embedder: `{ablation_data['embedder_backend']}` | "
                f"Reranker: `{ablation_data['reranker_backend']}` | "
                f"Chunks: `{ablation_data['corpus_chunks']}` | "
                f"Queries: `{ablation_data['queries_evaluated']}`"
            )
            ab_df = pd.DataFrame(
                [
                    {
                        "Method": m["label"],
                        "Config": m["name"],
                        "Recall@5": m["recall_at_5"],
                        "MRR@5": m["mrr_at_5"],
                        "Median Latency (ms)": m["median_latency_ms"],
                        "P95 Latency (ms)": m["p95_latency_ms"],
                    }
                    for m in ablation_data["methods"]
                ]
            )
            st.dataframe(ab_df, use_container_width=True)
            st.info(ablation_data["interpretation_note"])
        else:
            st.info("Run `python scripts/run_rag_ablation.py` or click **Run 5-Way RAG Ablation**.")

        st.markdown("---")
        st.subheader("Held-Out 54-Incident Benchmark & Error Analysis (Day 4)")
        bench_path = settings.artifacts_dir / "benchmark_results_54.json"
        if bench_path.exists():
            bench_data = json.loads(bench_path.read_text(encoding="utf-8"))
            bm = bench_data["metrics"]
            bla = bench_data["leakage_audit"]
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Top-1 Accuracy (54)", f"{bm['top1_root_cause_accuracy']:.2%}")
            b2.metric("Top-3 Accuracy (54)", f"{bm['top3_root_cause_accuracy']:.2%}")
            b3.metric("Context Precision@5", f"{bm['context_precision_at_5']:.4f}")
            b4.metric("Context Recall@5", f"{bm['context_recall_at_5']:.4f}")
            st.caption(
                f"Leakage Audit: `passed={bla['passed']}` (`violations={bla['leakage_violations']}`, "
                f"max Jaccard=`{bla['max_description_chunk_jaccard']}`) | "
                f"P50/P95: `{bm['p50_latency_ms']:.1f} / {bm['p95_latency_ms']:.1f} ms` | "
                f"Ragas: `{bm['ragas_status']}`"
            )

            ch_cols = st.columns(2)
            c1_path = settings.artifacts_dir / "charts" / "rag_ablation_54.png"
            c2_path = settings.artifacts_dir / "charts" / "diagnosis_ablation_54.png"
            c3_path = settings.artifacts_dir / "charts" / "per_root_cause_accuracy_54.png"
            if c1_path.exists():
                ch_cols[0].image(str(c1_path), caption="5-Way RAG Ablation (54 Held-Out Incidents)")
            if c2_path.exists():
                ch_cols[1].image(str(c2_path), caption="Diagnosis Ablation & Difficulty Breakdown")
            if c3_path.exists():
                st.image(str(c3_path), caption="Per-Root-Cause Top-1 Accuracy (54 Held-Out Incidents)")

            ea = bench_data["error_analysis"]
            with st.expander(
                f"Error Analysis (Wrong Top-1: {ea['incorrect_top1_count']}, "
                f"Misleading Docs: {ea['misleading_top1_docs_count']}, "
                f"Missing Evidence: {ea['missing_evidence_count']}, "
                f"Tool Failures: {ea['failed_tool_calls_count']})"
            ):
                if ea["incorrect_predictions"]:
                    st.markdown("**Incorrect Top-1 Predictions**")
                    st.dataframe(pd.DataFrame(ea["incorrect_predictions"]), use_container_width=True)
                if ea["misleading_docs"]:
                    st.markdown("**Misleading Top-1 Retrieved Documents**")
                    st.dataframe(pd.DataFrame(ea["misleading_docs"]), use_container_width=True)
                if ea["missing_evidence"]:
                    st.markdown("**Missing Evidence Cases**")
                    st.dataframe(pd.DataFrame(ea["missing_evidence"]), use_container_width=True)
        else:
            st.info("Run `python scripts/run_benchmark.py` to generate the 54-incident benchmark & charts.")

    # ------------------------------------------------------------------
    # PAGE 6: HUMAN APPROVAL
    # ------------------------------------------------------------------
    elif page == "Human Approval":
        st.title("Safety Gate & Human Approval Audit")
        st.info(
            "Safety Policy: SentinelAI never executes shell commands, infrastructure mutations, or "
            "automated rollbacks. Approvals and rejections below are simulated and persisted to `data/approvals.json`."
        )

        if active:
            gate = active.get("safety_gate", {})
            top1 = (active.get("hypotheses") or [{}])[0]
            st.markdown(
                f'<div class="sentinel-card-accent">'
                f'<h4>Proposed Remediation for {active["incident_id"]} — {active.get("incident_title", "")}</h4>'
                f'<p>Top Hypothesis: <strong>{top1.get("root_cause_label", "N/A")}</strong> '
                f'(Confidence: <code>{top1.get("confidence", 0.0):.0%}</code>) | '
                f'Risk Level: {_severity_badge(gate.get("risk_level", "MEDIUM"))} | '
                f'Confidence Flag: <code>{gate.get("confidence_flag", "OK")}</code></p>'
                f"</div>",
                unsafe_allow_html=True,
            )

            st.markdown("**Recommended Remediation Steps:**")
            for idx, step_txt in enumerate(gate.get("proposed_remediation", []), start=1):
                st.write(f"{idx}. {step_txt}")

            reviewer = st.text_input("Reviewer Identity", value="oncall-sre")
            notes = st.text_area("Approval / Rejection Notes", placeholder="Verified HikariCP pool saturation metrics and RUNBOOK-DB-001.")

            b1, b2 = st.columns(2)
            is_paused_interrupt = active.get("_checkpoint_status") == "paused_awaiting_approval" and bool(active.get("thread_id"))
            if b1.button("Approve Remediation (Simulated)", type="primary", use_container_width=True):
                if is_paused_interrupt:
                    resumed = resume_investigation(
                        thread_id=active["thread_id"],
                        decision="APPROVED",
                        reviewer=reviewer,
                        notes=notes,
                        settings=settings,
                    )
                    st.session_state["active_result"] = resumed
                    active = resumed
                    rec_info = resumed.get("human_decision", {})
                    st.success(f"Resumed LangGraph interrupt: APPROVED `{rec_info.get('approval_id', '')}`.")
                else:
                    rec = record_approval_decision(
                        investigation_state=active,
                        decision="APPROVED",
                        reviewer=reviewer,
                        notes=notes,
                        settings=settings,
                    )
                    active["safety_gate"]["approval_status"] = "APPROVED"
                    st.success(f"Recorded simulated APPROVAL `{rec.approval_id}` at `{rec.decided_at}`.")

            if b2.button("Reject Remediation", use_container_width=True):
                if is_paused_interrupt:
                    resumed = resume_investigation(
                        thread_id=active["thread_id"],
                        decision="REJECTED",
                        reviewer=reviewer,
                        notes=notes,
                        settings=settings,
                    )
                    st.session_state["active_result"] = resumed
                    active = resumed
                    rec_info = resumed.get("human_decision", {})
                    st.warning(f"Resumed LangGraph interrupt: REJECTED `{rec_info.get('approval_id', '')}`.")
                else:
                    rec = record_approval_decision(
                        investigation_state=active,
                        decision="REJECTED",
                        reviewer=reviewer,
                        notes=notes,
                        settings=settings,
                    )
                    active["safety_gate"]["approval_status"] = "REJECTED"
                    st.warning(f"Recorded REJECTION `{rec.approval_id}` at `{rec.decided_at}`.")
        else:
            st.warning("Run an incident investigation first in **Incident Investigation** to review and approve a remediation.")

        st.subheader("Persistent Investigation & Checkpoint History (SQLite)")
        inv_hist = list_investigation_history(settings=settings, limit=20)
        if inv_hist:
            st.dataframe(pd.DataFrame(inv_hist), use_container_width=True)
            thread_ids = [r["thread_id"] for r in inv_hist]
            sel_thread = st.selectbox("Inspect Conversation / Trace for Thread", thread_ids)
            col_l1, col_l2 = st.columns([1, 2])
            if col_l1.button("Load Thread Into Active View"):
                loaded = load_investigation_by_thread(sel_thread, settings=settings)
                if loaded:
                    st.session_state["active_result"] = loaded
                    st.success(f"Loaded thread `{sel_thread}`.")
            turns = get_conversation_history(sel_thread, settings=settings)
            if turns:
                with col_l2:
                    for t in turns:
                        st.caption(f"**{t['role'].upper()}** ({t['created_at']}): {t['content']}")
        else:
            st.caption("No persisted investigation threads yet.")

        st.subheader("Approval Audit History")
        history = load_approval_history(settings)
        if history:
            hist_df = pd.DataFrame([h.model_dump() for h in history])
            st.dataframe(hist_df, use_container_width=True)
        else:
            st.caption("No approval decisions recorded yet.")


if __name__ == "__main__":
    main()
