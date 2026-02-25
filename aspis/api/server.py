"""
ASPIS FastAPI Server — REST API for triggering analysis, retrieving reports,
and streaming live findings to the Streamlit dashboard.
"""

from __future__ import annotations
from datetime import datetime
from typing import Any

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from loguru import logger

from aspis.telemetry.simulator import CosmosJobSimulator
from aspis.agents.orchestrator import ASPISOrchestrator
from aspis.storage.telemetry_store import TelemetryStore


# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ASPIS — Autonomous Pipeline Intelligence System",
    description="Self-healing, self-optimizing, drift-aware Cosmos pipeline AI",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Singletons
_orchestrator = ASPISOrchestrator()
_simulator = CosmosJobSimulator()
_store = TelemetryStore()


# ── Request / Response models ──────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    job_name: str = Field("AdSelectionPipeline", description="Cosmos job name")
    date: str = Field(..., description="Partition date YYYY-MM-DD")
    skew_factor: float = Field(0.85, ge=0.0, le=1.0, description="Simulated skew factor")
    drift: bool = Field(True, description="Inject schema drift")
    metric_anomaly: bool = Field(True, description="Inject metric anomaly")


class TelemetryPayload(BaseModel):
    job_name: str
    date: str
    metrics: list[dict[str, Any]]
    schema: dict[str, str] = {}
    prev_schema: dict[str, str] = {}
    logical_plan: str = ""
    metadata: dict[str, Any] = {}


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    return {
        "service": "ASPIS",
        "version": "0.1.0",
        "status": "running",
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


@app.post("/analyze/demo", tags=["Analysis"])
def analyze_demo(req: AnalyzeRequest, background_tasks: BackgroundTasks):
    """
    Run ASPIS analysis on a simulated (demo) Cosmos job.
    Simulates skew + schema drift + metric anomaly.
    """
    logger.info(f"API: demo analysis for {req.job_name} @ {req.date}")

    telemetry = _simulator.generate_skewed_job(
        job_name=req.job_name,
        date=req.date,
        skew_factor=req.skew_factor,
        drift=req.drift,
        metric_anomaly=req.metric_anomaly,
    )

    report = _orchestrator.analyze(telemetry)
    report["job_name"] = req.job_name
    report["date"] = req.date

    # Persist in background
    background_tasks.add_task(
        _store.save_report, req.job_name, req.date, report
    )
    background_tasks.add_task(
        _store.append_metrics, req.job_name, telemetry["metrics"]
    )

    return report


@app.post("/analyze", tags=["Analysis"])
def analyze_real(payload: TelemetryPayload, background_tasks: BackgroundTasks):
    """
    Run ASPIS analysis on real telemetry provided in the request body.
    Use this to integrate with live Cosmos job completion events.
    """
    logger.info(f"API: real analysis for {payload.job_name} @ {payload.date}")
    telemetry = payload.model_dump()
    report = _orchestrator.analyze(telemetry)
    report["job_name"] = payload.job_name
    report["date"] = payload.date

    background_tasks.add_task(_store.save_report, payload.job_name, payload.date, report)
    background_tasks.add_task(_store.append_metrics, payload.job_name, payload.metrics)

    return report


@app.get("/reports", tags=["Reports"])
def list_reports(job_name: str | None = None):
    """List all saved ASPIS analysis reports."""
    return {"reports": _store.list_reports(job_name)}


@app.get("/reports/latest/{job_name}", tags=["Reports"])
def get_latest_report(job_name: str):
    """Get the latest ASPIS report for a specific job."""
    report = _store.get_latest_report(job_name)
    if not report:
        raise HTTPException(status_code=404, detail=f"No reports found for '{job_name}'")
    return report


@app.get("/metrics/{job_name}", tags=["Metrics"])
def get_metrics(job_name: str, start_date: str | None = None, end_date: str | None = None):
    """Retrieve stored metrics for a Cosmos job."""
    df = _store.get_metrics(job_name, start_date, end_date)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No metrics found for '{job_name}'")
    return {"job_name": job_name, "records": df.to_dict(orient="records")}


@app.get("/jobs", tags=["Jobs"])
def list_jobs():
    """List all Cosmos jobs that ASPIS has telemetry for."""
    return {"jobs": _store.all_job_names()}
