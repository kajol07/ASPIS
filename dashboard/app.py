"""
ASPIS Streamlit Dashboard — Real-time visualization of pipeline intelligence.

Shows:
  - Live ASPIS analysis results for simulated / real Cosmos jobs
  - Skew probability heatmap per join column
  - Metric drift time-series with anomaly markers
  - Schema change diff view
  - Cost savings summary
  - Auto-generated SCOPE fix patches
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import json
import sys
import os

# Make aspis importable from dashboard/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from aspis.telemetry.simulator import CosmosJobSimulator
from aspis.agents.orchestrator import ASPISOrchestrator
from aspis.storage.telemetry_store import TelemetryStore

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ASPIS — Pipeline Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card { background: #1a1d27; border-radius: 10px; padding: 16px;
                   border-left: 4px solid #00d4ff; margin-bottom: 8px; }
    .critical { border-left-color: #ff4444 !important; }
    .warning  { border-left-color: #ffaa00 !important; }
    .ok       { border-left-color: #00cc66 !important; }
    .stCode   { font-size: 12px; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.shields.io/badge/ASPIS-AI%20Pipeline%20Intelligence-blue", width=200)
    st.title("🛡️ ASPIS Control Panel")
    st.markdown("---")

    job_name = st.selectbox(
        "Cosmos Job",
        ["AdSelectionPipeline", "BidPricePipeline", "AudienceSegmentJob", "RevenueAttributionJob"],
    )
    date = st.date_input("Partition Date", value=pd.Timestamp("2026-02-25"))
    date_str = date.strftime("%Y-%m-%d")

    st.markdown("### ⚙️ Simulation Controls")
    skew_factor = st.slider("Skew Factor", 0.0, 1.0, 0.85, 0.05,
                            help="Higher = more join skew injected")
    drift = st.checkbox("Inject Schema Drift", value=True)
    metric_anomaly = st.checkbox("Inject Metric Anomaly", value=True)

    st.markdown("---")
    run_btn = st.button("🚀 Run ASPIS Analysis", type="primary", use_container_width=True)


# ── Main content ───────────────────────────────────────────────────────────────
st.title("🛡️ ASPIS — Autonomous Pipeline Intelligence System")
st.caption("Self-healing · Self-optimizing · Drift-aware Cosmos Pipelines")
st.markdown("---")

if run_btn or "report" not in st.session_state:
    with st.spinner(f"🔍 Running AI agents on **{job_name}** @ {date_str}..."):
        simulator = CosmosJobSimulator()
        telemetry = simulator.generate_skewed_job(
            job_name=job_name,
            date=date_str,
            skew_factor=skew_factor,
            drift=drift,
            metric_anomaly=metric_anomaly,
        )
        orchestrator = ASPISOrchestrator()
        report = orchestrator.analyze(telemetry)
        st.session_state["report"] = report
        st.session_state["telemetry"] = telemetry

report = st.session_state.get("report", {})
telemetry = st.session_state.get("telemetry", {})

if not report:
    st.info("👈 Click **Run ASPIS Analysis** to start.")
    st.stop()

# ── KPI Row ────────────────────────────────────────────────────────────────────
findings = report.get("findings", [])
cost = report.get("cost_analysis", {})
fixes = report.get("auto_fixes", [])

n_critical = sum(1 for f in findings if f["severity"] == "critical")
n_warning = sum(1 for f in findings if f["severity"] == "warning")
n_ok = sum(1 for f in findings if f["severity"] == "ok")
elapsed = report.get("elapsed_seconds", 0)

col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("🔴 Critical", n_critical, delta=None)
col2.metric("🟡 Warnings", n_warning)
col3.metric("🟢 OK", n_ok)
col4.metric("⚡ Fixes Generated", len(fixes))
col5.metric("⏱️ Analysis Time", f"{elapsed:.2f}s")
col6.metric("💰 AU Saved", cost.get("tokens_saved", "—"),
            delta=f"-{cost.get('savings_pct', 0):.0f}%" if cost else None,
            delta_color="inverse")

st.markdown("---")

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🧠 Findings", "📊 Metric Drift", "🧬 Schema Changes", "💰 Cost Analysis", "⚡ SCOPE Fixes"
])

# ── Tab 1: Findings ───────────────────────────────────────────────────────────
with tab1:
    st.subheader("🔍 AI Agent Findings")
    if not findings:
        st.success("No issues detected.")
    else:
        severity_colors = {"critical": "🔴", "warning": "🟡", "ok": "🟢", "info": "🔵"}
        for f in findings:
            icon = severity_colors.get(f["severity"], "⚪")
            with st.expander(f"{icon} [{f['module']}] {f['message'][:80]}...", expanded=(f["severity"] == "critical")):
                st.markdown(f"**Module:** {f['module']}")
                st.markdown(f"**Severity:** `{f['severity'].upper()}`")
                st.markdown(f"**Finding:** {f['message']}")
                st.markdown(f"**Business Impact:** {f.get('impact', '—')}")

# ── Tab 2: Metric Drift ───────────────────────────────────────────────────────
with tab2:
    st.subheader("📉 Metric Drift Time-Series")
    metrics = telemetry.get("metrics", [])
    if metrics:
        df = pd.DataFrame(metrics)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])

            for col in ["impression_count", "revenue_usd", "quick_back_rate", "null_rate"]:
                if col not in df.columns:
                    continue
                fig = px.line(df, x="date", y=col, title=f"📊 {col}",
                              template="plotly_dark", markers=True)
                # Highlight last point (anomaly candidate)
                fig.add_scatter(x=[df["date"].iloc[-1]], y=[df[col].iloc[-1]],
                                mode="markers", marker=dict(color="red", size=12),
                                name="Latest (check)")
                fig.update_layout(height=250, margin=dict(t=40, b=20))
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No metric data available.")

# ── Tab 3: Schema Changes ─────────────────────────────────────────────────────
with tab3:
    st.subheader("🧬 Schema Evolution Diff")
    prev_schema = telemetry.get("prev_schema", {})
    curr_schema = telemetry.get("schema", {})

    if prev_schema and curr_schema:
        all_fields = sorted(set(prev_schema) | set(curr_schema))
        rows = []
        for f in all_fields:
            old_t = prev_schema.get(f, "—")
            new_t = curr_schema.get(f, "—")
            status = "✅ Unchanged" if old_t == new_t else (
                "🆕 Added" if old_t == "—" else (
                    "❌ Dropped" if new_t == "—" else "⚠️ Changed"
                )
            )
            rows.append({"Field": f, "Previous Type": old_t, "Current Type": new_t, "Status": status})

        schema_df = pd.DataFrame(rows)
        changed = schema_df[schema_df["Status"] != "✅ Unchanged"]
        st.dataframe(changed if not changed.empty else schema_df,
                     use_container_width=True, height=400)

        n_changes = len(changed)
        st.metric("Fields Changed", n_changes, delta=f"+{n_changes}" if n_changes else None,
                  delta_color="inverse")
    else:
        st.info("No previous schema baseline for comparison.")

# ── Tab 4: Cost Analysis ──────────────────────────────────────────────────────
with tab4:
    st.subheader("💰 Cost & Runtime Prediction")
    if cost:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Before ASPIS")
            st.metric("Runtime", f"{cost.get('predicted_runtime_mins', '?')} min")
            st.metric("AU Tokens", f"{cost.get('predicted_au', '?'):,}")
            st.metric("Est. Cost", f"${cost.get('estimated_cost_usd', '?')}")
        with c2:
            st.markdown("#### After ASPIS Optimization")
            st.metric("Runtime", f"{cost.get('optimized_runtime_mins', '?')} min",
                      delta=f"-{cost.get('savings_pct', 0):.0f}%", delta_color="inverse")
            st.metric("AU Tokens", f"{cost.get('optimized_au', '?'):,}",
                      delta=f"-{cost.get('tokens_saved', 0):,}", delta_color="inverse")
            st.metric("Est. Cost", f"${cost.get('optimized_cost_usd', '?')}",
                      delta=f"-${cost.get('cost_saved_usd', '?')}", delta_color="inverse")

        # Bar chart
        fig = go.Figure(data=[
            go.Bar(name="Before", x=["Runtime (min)", "AU Tokens / 10"],
                   y=[cost.get("predicted_runtime_mins", 0), cost.get("predicted_au", 0) / 10],
                   marker_color="#ff4444"),
            go.Bar(name="After", x=["Runtime (min)", "AU Tokens / 10"],
                   y=[cost.get("optimized_runtime_mins", 0), cost.get("optimized_au", 0) / 10],
                   marker_color="#00cc66"),
        ])
        fig.update_layout(barmode="group", template="plotly_dark",
                          title="Before vs After Optimization", height=350)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No cost data available.")

# ── Tab 5: SCOPE Fixes ────────────────────────────────────────────────────────
with tab5:
    st.subheader("⚡ Auto-Generated SCOPE Fixes")
    if fixes:
        for i, fix in enumerate(fixes, 1):
            auto_badge = "🤖 Auto-Applied" if fix.get("auto_applied") else "📋 Proposal"
            with st.expander(f"Fix #{i}: {fix['title']} — {auto_badge}", expanded=(i == 1)):
                st.code(fix["patch"], language="sql")
                st.caption(f"Source: {fix.get('source', 'aspis-agent')} | "
                           f"Type: {fix.get('action_type', '—')}")
    else:
        st.success("✅ No fixes required — pipeline is healthy!")

st.markdown("---")
st.caption(f"ASPIS v0.1.0 · Analysis completed in {elapsed:.3f}s · "
           f"Hackathon 2026 · Built with ❤️ for Cosmos pipelines")
