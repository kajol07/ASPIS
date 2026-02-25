# 🛡️ ASPIS — Autonomous Pipeline Intelligence System

> **Self-healing, self-optimizing, drift-aware Cosmos/SCOPE pipelines powered by AI Agents.**

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Hackathon](https://img.shields.io/badge/Built%20For-Hackathon%202026-orange)]()
[![CI](https://github.com/<your-username>/ASPIS/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/ASPIS/actions)

---

## 🚨 The Problem

Modern Cosmos/SCOPE data pipelines fail silently because of:

| Problem | Impact |
|---|---|
| Schema drift | Pipeline crash, silent data loss |
| Join skew (e.g., `auction_id_64`) | Job runs 10× slower |
| Partition imbalance | Wasted cluster tokens |
| Metric corruption | Wrong business decisions |
| Late/missing partitions | Downstream SLA breach |
| Cost overruns | Budget alerts at 3 AM |

**Today:** Engineers debug manually. Logs are reactive. Optimization is tribal knowledge.

**ASPIS:** Makes Cosmos pipelines **self-aware**, **predictive**, and **self-healing**.

---

## 🧠 Architecture

```
Cosmos / SCOPE Jobs
        ↓
Execution Metrics + Logical Plan + Schema Snapshot
        ↓
Telemetry Store (Parquet / Delta)
        ↓
┌──────────────────────────────────────┐
│           ASPIS AI Orchestrator      │
│  ┌──────────────┐ ┌───────────────┐  │
│  │ Skew Agent   │ │ Schema Agent  │  │
│  ├──────────────┤ ├───────────────┤  │
│  │ Drift Agent  │ │ Cost Agent    │  │
│  ├──────────────┤ ├───────────────┤  │
│  │ Healer Agent │ │ LLM Optimizer │  │
│  └──────────────┘ └───────────────┘  │
└──────────────────────────────────────┘
        ↓
Action Engine
  ├── Auto Repartition
  ├── Auto Cast Fix
  ├── Broadcast Suggestion
  ├── Backfill Trigger
  └── SCOPE Code Patch Proposal
        ↓
Streamlit Dashboard + FastAPI
```

---

## 🔥 Core AI Modules

### 1️⃣ Join Skew Predictor (XGBoost)
- Input: logical plan, column cardinality, historical shuffle metrics
- Output: `"High skew on auction_id_64. Recommend salting or repartition."`
- Auto-generates fix in SCOPE syntax

### 2️⃣ Schema Semantic Intelligence (Sentence Embeddings)
- Detects renamed columns, moved nested fields, type changes
- `"slot_position" ↔ "ad_slot_position"` → 95% semantic similarity → auto-mapping

### 3️⃣ Data Metric Drift Brain (IsolationForest + Prophet)
- Detects: impression spikes, revenue inconsistency, missing deciles
- Scores: **business impact**, not just anomaly flags

### 4️⃣ Cost Optimization Intelligence
- Predicts estimated runtime, shuffle size, and cluster token cost **before execution**
- Proactive, not reactive

### 5️⃣ Self-Healing Engine
- Auto-applies: cast fixes, null handling, partition regeneration
- Zero engineer intervention for common issues

### 6️⃣ LLM SCOPE Code Optimizer (OpenAI)
- Given logical plan + schema + metrics → rewrites SCOPE query
- Before: `SELECT ... FROM T1 JOIN T2 ON auction_id_64`
- After: Optimized with proper distribution hints

---

## 📁 Project Structure

```
ASPIS/
├── main.py                          # CLI entry point
├── requirements.txt
├── .env.example
├── aspis/
│   ├── agents/
│   │   ├── orchestrator.py          # Central AI agent coordinator
│   │   ├── skew_agent.py            # Join skew detection + fix
│   │   ├── schema_agent.py          # Schema evolution intelligence
│   │   ├── drift_agent.py           # Metric drift detection
│   │   ├── cost_agent.py            # Runtime & cost prediction
│   │   ├── healer_agent.py          # Self-healing executor
│   │   └── llm_optimizer.py         # LLM-based code rewriter
│   ├── telemetry/
│   │   ├── collector.py             # Cosmos job metrics collector
│   │   ├── store.py                 # Parquet telemetry store
│   │   └── simulator.py             # Cosmos job simulator (demo)
│   ├── models/
│   │   ├── skew_predictor.py        # XGBoost skew model
│   │   ├── drift_detector.py        # IsolationForest + Prophet
│   │   ├── schema_embedder.py       # Semantic schema comparison
│   │   └── cost_predictor.py        # GBM cost/runtime model
│   ├── healing/
│   │   ├── auto_fix.py              # Auto-fix engine
│   │   └── patch_generator.py       # SCOPE code patch generator
│   ├── api/
│   │   └── server.py                # FastAPI REST API
│   └── utils/
│       └── helpers.py
├── dashboard/
│   └── app.py                       # Streamlit dashboard
├── data/
│   └── schema_snapshots/
├── tests/
│   ├── test_skew_predictor.py
│   ├── test_drift_detector.py
│   └── test_schema_embedder.py
└── .github/workflows/ci.yml
```

---

## ⚙️ Quick Start

```bash
# 1. Clone
git clone https://github.com/<your-username>/ASPIS.git
cd ASPIS

# 2. Virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
source venv/bin/activate # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure
cp .env.example .env
# Add your OpenAI API key in .env

# 5. Run full pipeline (demo mode)
python main.py --mode demo

# 6. Launch dashboard
streamlit run dashboard/app.py

# 7. Launch API
uvicorn aspis.api.server:app --reload
```

---

## 🏅 Demo Flow

| Step | What Happens |
|---|---|
| 1 | Simulate Cosmos job with `auction_id_64` join skew |
| 2 | ASPIS detects skew risk (XGBoost: 92% probability) |
| 3 | Predicted runtime: **45 minutes** |
| 4 | AI applies repartition + distribution hint |
| 5 | New predicted runtime: **12 minutes** |
| 6 | Dashboard shows: **$2,400 tokens saved** |

---

## 🧩 Tech Stack

| Layer | Technology |
|---|---|
| AI Agents | Custom multi-agent orchestration |
| ML Models | XGBoost, scikit-learn, IsolationForest |
| Time-Series | Prophet, rolling z-score |
| Schema AI | sentence-transformers (MiniLM) |
| LLM | OpenAI GPT-4o / local LLM |
| API | FastAPI |
| Dashboard | Streamlit |
| Storage | Parquet (Delta-compatible) |

---

## 📜 License

MIT License — see [LICENSE](LICENSE)

---

## 🏆 Hackathon 2026 — Built with ❤️ by Team ASPIS
