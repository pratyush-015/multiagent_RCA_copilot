# SentinelAI — Multi-Agent Incident Root-Cause Analysis and Reliability Copilot

**SentinelAI** is an end-to-end multi-agent Site Reliability Engineering (SRE) copilot that triages production-style incidents, analyzes application logs and metric time series with machine learning, retrieves relevant runbooks and historical postmortems using hybrid RAG, synthesizes top-3 ranked root-cause hypotheses with source citations, and enforces a human-in-the-loop safety gate before remediation approval.

> **Execution Mode & Data Notice:** The default P0 MVP runs in `local_demo` mode with **zero paid API keys, zero cloud credentials, and zero external services**. All preloaded incidents, logs, metrics, runbooks, and postmortems are **deterministic synthetic data** (`seed=42`) created for demonstration and reproducible benchmarking.

---

## 1. Problem Statement

During high-severity outages, on-call engineers must correlate fragmented signals across logs, time-series metrics, deployment histories, and scattered runbooks under intense time pressure. Manual triage slows Mean Time to Resolution (MTTR) and increases the risk of applying an unsafe remediation.

SentinelAI addresses this by orchestrating five specialized agents over a shared **LangGraph** state, pairing **Scikit-learn** anomaly detection and classification with **Qdrant + BM25 Reciprocal Rank Fusion** retrieval, while keeping humans firmly in control of any remediation decision.

---

## 2. System Architecture

```mermaid
flowchart LR
    UI["Streamlit Observability Dashboard"] -->|"Incident ID or Custom Text"| G["LangGraph StateGraph"]
    subgraph Agents["5-Node Multi-Agent Workflow"]
        A["A. Triage Agent"] --> B["B. Investigation Agent"]
        B --> C["C. Knowledge Agent"]
        C --> D["D. RCA Synthesis Agent"]
        D --> E["E. Safety & Human Approval Gate"]
    end
    G --> A
    B -->|"Query"| LOGS[("Synthetic Logs JSON")]
    B -->|"Query + IsolationForest + RF"| METRICS[("Synthetic Metrics CSV")]
    C -->|"Dense Vector Search"| QDRANT[("Persistent Local Qdrant")]
    C -->|"Keyword Search + RRF"| BM25["BM25Okapi Index"]
    E -->|"Simulated Approval Record"| AUDIT[("data/approvals.json")]
```

---

## 3. Technology Stack

| Layer | Technology | Role in SentinelAI |
| --- | --- | --- |
| Language | Python 3.11+ (tested on 3.12.4) | Core runtime |
| Agent Orchestration | **LangGraph** (`StateGraph`) | Shared-state 5-node workflow |
| LLM / Text Framework | **LangChain** (`langchain-core`, `langchain-text-splitters`) | Document chunking & P1 LLM adapter |
| Vector Database | **Qdrant** (`qdrant-client`, persistent local storage) | Dense semantic retrieval + metadata filters |
| Keyword Retrieval | **BM25** (`rank-bm25`) | Exact error-code and keyword matching |
| Hybrid Fusion | **Reciprocal Rank Fusion (RRF, k=60)** | Combining dense + sparse rankings |
| Embeddings | **Sentence Transformers** (`all-MiniLM-L6-v2`) + hash fallback | 384-d embeddings with offline resilience |
| Machine Learning | **Scikit-learn** (`IsolationForest`, `RandomForestClassifier`) | Anomaly detection & metric-signature classification |
| Frontend & Charts | **Streamlit** + **Plotly** | Dark-themed observability dashboard |
| Data Processing | **Pandas** + **NumPy** + **Pydantic** | Time-series processing & schema validation |
| Testing & Config | **Pytest** + **python-dotenv** | Automated verification & `.env` configuration |

---

## 4. LangGraph Multi-Agent Workflow

All five nodes communicate exclusively through `InvestigationState` (`TypedDict`) in `src/sentinelai/agents/graph.py`:

1. **Triage Agent (`triage.py`)**: Classifies affected service, severity (`CRITICAL`/`HIGH`/`MEDIUM`/`LOW`), incident category, and investigation plan.
2. **Investigation Agent (`investigator.py`)**: Queries application logs (`LOG-xxx`), extracts error codes and stack traces, analyzes 6 numerical metrics (`METRIC-xxx`) with **Isolation Forest**, and predicts root-cause probabilities using a Scikit-learn **Random Forest** classifier.
3. **Knowledge Agent (`knowledge.py`)**: Queries the persistent local **Qdrant** collection and **BM25** index with service/severity metadata filtering, fusing results via **Reciprocal Rank Fusion (RRF)**.
4. **RCA Synthesis Agent (`synthesizer.py`)**: Combines ML probabilities, deterministic rule scores, and retrieved knowledge into **top-3 ranked root-cause hypotheses** with supporting evidence, contradicting caveats, source citations (`LOG-xxx`, `METRIC-xxx`, `RUNBOOK-xxx`, `INCIDENT-xxx`), and recommended fixes.
5. **Safety & Human Approval Agent (`safety_gate.py`)**: Checks evidence sufficiency, raises `LOW_CONFIDENCE` or `CONTRADICTORY` flags when ML and rules diverge, assigns risk level, and enforces explicit human approval before any remediation is marked `APPROVED` (simulated and logged to `data/approvals.json`; no real infrastructure commands run).

> **Transparency Note:** In `local_demo` mode, agent reasoning uses transparent deterministic rules, Isolation Forest, Random Forest, and hybrid RAG — it does **not** simulate or claim autonomous paid LLM reasoning.

---

## 5. RAG Architecture

- **Ingestion & Chunking (`rag/ingestion.py`)**: Loads 12 runbooks and 12 historical postmortems, splits them with `RecursiveCharacterTextSplitter`, and attaches `doc_id`, `doc_type`, `service`, `severity`, `root_cause_key`, and `source`.
- **Embeddings (`rag/embeddings.py`)**: Uses `sentence-transformers/all-MiniLM-L6-v2` (384-d) when locally cached/available, with a deterministic 384-d n-gram hashing fallback (`DeterministicHashEmbeddings`) for zero-latency offline environments.
- **Persistent Vector Store (`rag/vector_store.py`)**: Stores vectors in `data/qdrant/` with payload filtering (`service`, `severity`, `doc_type`).
- **Hybrid Search + RRF (`rag/hybrid_search.py`)**: Fuses dense Qdrant rankings and `BM25Okapi` rankings via $\text{RRF}(d) = \sum \frac{1}{60 + \text{rank}(d)}$, plus a `BaseReranker` hook for P1 cross-encoder reranking.

---

## 6. Machine Learning Methodology

1. **Anomaly Detection (`ml/anomaly_detection.py`)**: Fits `StandardScaler` + `IsolationForest(n_estimators=120)` on the baseline window of 6 metrics (`cpu_utilization`, `memory_utilization`, `request_latency_ms`, `http_error_rate`, `db_connection_utilization`, `queue_length`) alongside statistical threshold checks.
2. **Root-Cause Classification (`ml/diagnosis.py`)**: Trains a `RandomForestClassifier` over metric delta, peak, and threshold-breach feature vectors. Predictions are explicitly labeled `ml_predicted_root_cause` and kept separate from `compute_rule_based_scores()` so users and evaluators can inspect model vs. rule agreement.

---

## 7. Synthetic Dataset Description

Generated deterministically via `src/sentinelai/data/generators.py` (`seed=42`):

- **15 labelled synthetic incident scenarios** covering all **12 required root-cause categories**, including the preloaded demo scenario **`INC-DEMO-001: Checkout Latency Spike at 14:05`**:
  1. Database connection pool exhaustion
  2. CPU saturation
  3. Memory leak
  4. Cache failure or cache miss storm
  5. Payment gateway timeout
  6. Queue backlog
  7. Slow database queries
  8. Faulty software deployment
  9. DNS resolution failure
  10. Disk pressure
  11. Network packet loss
  12. Authentication service failure
- **900 metric observations** (`60` 1-minute points per incident: 40 baseline + 20 incident window).
- **76 structured application logs** (`INFO`, `WARN`, `ERROR`, `FATAL`, with realistic stack traces).
- **24 knowledge documents** (12 `RUNBOOK-*` guides + 12 `INCIDENT-*` postmortems).

---

## 8. Installation & Execution

### Install Dependencies

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

*(Optional: copy `.env.example` to `.env` to customize settings.)*

### Seed Data & Local Qdrant Store

```bash
python scripts/seed_data.py
```

### Run the Streamlit Dashboard

```bash
streamlit run app.py
```

Open `http://localhost:8501`, select **`INC-DEMO-001 — Checkout Latency Spike at 14:05`**, click **Run Investigation**, inspect logs/metrics/RAG evidence, and approve or reject the simulated remediation under **Human Approval**.

### Run Reproducible Evaluation

```bash
python scripts/run_eval.py
```

Outputs are saved to `artifacts/`:
- `artifacts/evaluation_results.json`
- `artifacts/evaluation_report.md`
- `artifacts/resume_metrics.json`
- `artifacts/resume_bullets.md`

### Run Unit Tests

```bash
pytest -v
```

### Live OpenTelemetry Demo Integration (Day 1 Upgrade)

SentinelAI integrates the maintained [OpenTelemetry Demo](infra/opentelemetry-demo) Docker Compose stack via [infra/compose.sentinel.yaml](infra/compose.sentinel.yaml) and [infra/otelcol-config-sentinel.yml](infra/otelcol-config-sentinel.yml), supporting both `synthetic` and `live_otel` telemetry sources with an explicit source indicator badge in the UI and investigation outputs.

1. **Start the OpenTelemetry Demo stack:**
   ```bash
   python scripts/otel_demo.py up
   python scripts/otel_demo.py status
   ```
2. **Inject a fault scenario** (CPU, latency, database/catalog, payment/cart service failure, or queue backlog):
   ```bash
   python scripts/otel_demo.py fault payment_service_failure
   # Or via Streamlit -> Observability -> Fault Injection Lab (OTel Demo)
   ```
3. **Observe & investigate live telemetry in SentinelAI:**
   - Open `streamlit run app.py` and switch the sidebar **Telemetry Source** selector to **Live OpenTelemetry Demo**.
   - Inspect **Observability** for live Prometheus service-level performance monitoring, OpenTelemetry trace spans (Jaeger + OTLP JSONL), live logs, trace-to-log correlation, and reconstructed incident timelines.
   - Run **Incident Investigation** with **Live OpenTelemetry Incident** to synthesize hypotheses grounded in live traces, logs, and Prometheus metrics.
4. **Reset faults / stop stack:**
   ```bash
   python scripts/otel_demo.py clear-faults
   python scripts/otel_demo.py down
   ```

---

## 9. Dashboard Screenshots

Once running locally (`streamlit run app.py`), capture screenshots of these views for your final submission report:
- `Incident Investigation` — 5-node LangGraph trace + Top-3 hypotheses with `LOG-*`, `METRIC-*`, `RUNBOOK-*`, `INCIDENT-*` citations.
- `Observability` — 6-panel Plotly telemetry chart with red Isolation Forest anomaly markers + Log Explorer.
- `Knowledge Base` — Hybrid BM25 + Qdrant RRF scores and full retrieved text snippets.
- `Evaluation` & `Human Approval` — Benchmark metrics and simulated approval audit log.

---

## 10. Evaluation Methodology

`scripts/run_eval.py` evaluates every synthetic incident using **leave-one-out** ML training (the classifier never trains on the incident being evaluated) and computes:
- **Top-1 & Top-3 Root-Cause Accuracy** against ground-truth labels
- **ML-Only Leave-One-Out Top-1 Accuracy** (isolating the Random Forest classifier from text rules)
- **Retrieval Recall@5 & MRR@5** against expected runbook and historical incident IDs
- **Median & P95 Investigation Latency (ms)**

See `artifacts/evaluation_report.md` after running `python scripts/run_eval.py` for exact measured results. Faithfulness is explicitly marked **Not evaluated** until an LLM-based RAGAS judge is configured in P1.

---

## 11. Implemented (P0) vs. Planned (P1)

| Feature | Status | Notes |
| --- | --- | --- |
| 5-Node LangGraph RCA Workflow | **Implemented (P0)** | `triage_agent -> investigation_agent -> knowledge_agent -> synthesis_agent -> safety_gate_agent` |
| Deterministic Local Demo Mode | **Implemented (P0)** | Works offline with zero API keys |
| Persistent Local Qdrant + BM25 + RRF | **Implemented (P0)** | Metadata filtering + full source attribution |
| Isolation Forest + Random Forest ML | **Implemented (P0)** | 6-metric anomaly detection & signature classification |
| Streamlit Dark-Theme Dashboard | **Implemented (P0)** | 6 interactive pages + Plotly charts |
| Simulated Human Approval Audit | **Implemented (P0)** | Persisted to `data/approvals.json` |
| Reproducible Evaluation & Artifacts | **Implemented (P0)** | `scripts/run_eval.py` |
| OpenTelemetry Demo & Prometheus Live Ingestion | **Implemented (Day 1)** | `src/sentinelai/telemetry/` + `infra/compose.sentinel.yaml` (traces, logs, PromQL, correlation, timeline, fault injection) |
| Live LLM Synthesis (OpenAI/Gemini/Claude) | **Planned (P1)** | Interface stub in `agents/llm_adapter.py` |
| Cross-Encoder Reranker & Cloud Qdrant | **Planned (P1)** | Hooks in `rag/hybrid_search.py` & `rag/vector_store.py` |
| RAGAS Faithfulness Evaluation | **Planned (P1)** | Placeholder guarded in `evaluation/metrics.py` |
| FastAPI Backend, Docker, CI/CD, AWS/Azure | **Planned (P1)** | See deployment plan below |

---

## 12. Current Limitations & Future Cloud Deployment Plan

- **Limitations**: Evaluation uses 15 synthetic scenarios rather than live production traffic; `local_demo` synthesis is rule/ML-based rather than generative LLM prose; approvals are simulated locally with no real Kubernetes/DB execution.
- **Future AWS/Azure Deployment Plan (P1)**:
  - Containerize Streamlit UI + FastAPI RCA service on **AWS ECS Fargate** (or Azure Container Apps) behind an ALB.
  - Connect **OpenTelemetry Collector** -> Amazon Managed Service for Prometheus / CloudWatch Logs.
  - Upgrade Qdrant local storage to **Qdrant Cloud** (or Qdrant on EKS/ECS with EFS persistence) via `QDRANT_URL`.
  - Enable Bedrock / OpenAI / Gemini models in `agents/llm_adapter.py`, add cross-encoder reranking, and run **GitHub Actions CI** (`pytest` + `ruff`) on pull requests.
