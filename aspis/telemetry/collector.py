"""
Telemetry Collector — Captures execution metrics, schema snapshots, and logical
plans from real Cosmos job executions via the SCOPE Studio / Cosmos REST API.
"""

from __future__ import annotations
import json
import os
from datetime import datetime
from pathlib import Path
from loguru import logger
from typing import Any

import pandas as pd


class TelemetryCollector:
    """
    Captures and persists Cosmos job telemetry for ASPIS analysis.
    In production: hooks into Cosmos job completion events.
    In dev/demo: reads from local JSON or Parquet snapshots.
    """

    def __init__(self, store_path: str = "data/telemetry"):
        self.store_path = Path(store_path)
        self.store_path.mkdir(parents=True, exist_ok=True)

    def collect_from_job_view(self, job_view: dict[str, Any]) -> dict[str, Any]:
        """
        Transform a SCOPE Studio job view payload into ASPIS telemetry format.

        Args:
            job_view: Raw job view dict (from scope-studio_jobview tool)

        Returns:
            Normalized telemetry dict
        """
        metrics = self._extract_metrics(job_view)
        schema = self._extract_schema(job_view)
        logical_plan = job_view.get("script", "")

        telemetry = {
            "job_name": job_view.get("jobName", "unknown"),
            "date": job_view.get("submitTime", datetime.utcnow().isoformat())[:10],
            "metrics": metrics,
            "schema": schema,
            "prev_schema": self._load_previous_schema(job_view.get("jobName", "unknown")),
            "logical_plan": logical_plan,
            "metadata": {
                "job_id": job_view.get("jobId"),
                "vc": job_view.get("vc"),
                "status": job_view.get("status"),
                "au_limit": job_view.get("auLimit"),
            },
        }

        # Persist for future baseline comparison
        self._persist(telemetry)
        return telemetry

    def collect_from_parquet(self, path: str) -> dict[str, Any]:
        """Load telemetry from a Parquet file."""
        df = pd.read_parquet(path)
        return {
            "job_name": Path(path).stem,
            "date": datetime.utcnow().strftime("%Y-%m-%d"),
            "metrics": df.to_dict(orient="records"),
            "schema": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "prev_schema": {},
            "logical_plan": "",
            "metadata": {"source": path},
        }

    def collect_from_json(self, path: str) -> dict[str, Any]:
        """Load telemetry from a JSON snapshot file."""
        with open(path) as f:
            return json.load(f)

    def save_schema_baseline(self, job_name: str, schema: dict) -> None:
        """Persist current schema as baseline for future drift comparison."""
        path = self.store_path / f"{job_name}_schema_baseline.json"
        with open(path, "w") as f:
            json.dump(schema, f, indent=2)
        logger.debug(f"Schema baseline saved: {path}")

    # ── Private helpers ────────────────────────────────────────────────────

    def _extract_metrics(self, job_view: dict) -> list[dict]:
        """Extract vertex-level metrics from job view."""
        vertices = job_view.get("vertices", [])
        metrics = []
        for v in vertices:
            metrics.append({
                "date": job_view.get("submitTime", "")[:10],
                "vertex": v.get("name", ""),
                "vertex_duration_secs": v.get("durationMs", 0) / 1000,
                "shuffle_bytes": v.get("shuffleBytes", 0),
                "row_count": v.get("outputRows", 0),
                "distinct_count": v.get("distinctCount", 0),
                "au_consumed": v.get("auConsumed", 0),
                "impression_count": v.get("outputRows", 0),
                "revenue_usd": 0.0,
                "quick_back_rate": 0.0,
                "fill_rate": 0.0,
                "null_rate": 0.0,
                "click_count": 0,
            })
        return metrics if metrics else [{}]

    def _extract_schema(self, job_view: dict) -> dict:
        """Extract output schema from job view outputs."""
        schema = {}
        for output in job_view.get("outputs", []):
            for col in output.get("columns", []):
                schema[col["name"]] = col.get("type", "string")
        return schema

    def _load_previous_schema(self, job_name: str) -> dict:
        """Load last saved schema baseline for this job."""
        path = self.store_path / f"{job_name}_schema_baseline.json"
        if path.exists():
            with open(path) as f:
                return json.load(f)
        return {}

    def _persist(self, telemetry: dict) -> None:
        """Save telemetry snapshot to disk."""
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        job = telemetry.get("job_name", "unknown").replace("/", "_")
        path = self.store_path / f"{job}_{ts}.json"
        with open(path, "w") as f:
            json.dump(telemetry, f, indent=2, default=str)
        logger.debug(f"Telemetry persisted: {path}")
