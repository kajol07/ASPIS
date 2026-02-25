"""
Telemetry Store — Persists and retrieves Cosmos job telemetry snapshots
using Parquet format (Delta-compatible) for efficient time-series queries.
"""

from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger


class TelemetryStore:
    """
    Parquet-backed store for ASPIS telemetry snapshots.
    Supports append, query by job/date range, and schema baseline management.
    """

    def __init__(self, base_path: str = "data/telemetry"):
        self.base = Path(base_path)
        self.base.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.base / "metrics"
        self.schema_path = self.base / "schemas"
        self.reports_path = self.base / "reports"
        for p in [self.metrics_path, self.schema_path, self.reports_path]:
            p.mkdir(exist_ok=True)

    def append_metrics(self, job_name: str, metrics: list[dict]) -> None:
        """
        Append job metrics to the Parquet store (partitioned by job name).

        Args:
            job_name: Cosmos job name
            metrics: List of metric dicts (time-ordered)
        """
        if not metrics:
            return
        df = pd.DataFrame(metrics)
        df["job_name"] = job_name
        df["ingested_at"] = datetime.utcnow().isoformat()

        file = self.metrics_path / f"{job_name}.parquet"
        if file.exists():
            existing = pd.read_parquet(file)
            df = pd.concat([existing, df], ignore_index=True).drop_duplicates(
                subset=["date", "job_name"] if "date" in df.columns else None
            )
        df.to_parquet(file, index=False)
        logger.debug(f"TelemetryStore: appended {len(metrics)} records for '{job_name}'")

    def get_metrics(
        self, job_name: str, start_date: str | None = None, end_date: str | None = None
    ) -> pd.DataFrame:
        """
        Retrieve metrics for a job, optionally filtered by date range.

        Returns:
            DataFrame or empty DataFrame if no data found
        """
        file = self.metrics_path / f"{job_name}.parquet"
        if not file.exists():
            return pd.DataFrame()
        df = pd.read_parquet(file)
        if start_date and "date" in df.columns:
            df = df[df["date"] >= start_date]
        if end_date and "date" in df.columns:
            df = df[df["date"] <= end_date]
        return df

    def save_schema_baseline(self, job_name: str, schema: dict) -> None:
        """Save schema snapshot as the current baseline for drift comparison."""
        path = self.schema_path / f"{job_name}_latest.json"
        data = {"job_name": job_name, "schema": schema, "saved_at": datetime.utcnow().isoformat()}
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.debug(f"Schema baseline saved for '{job_name}'")

    def load_schema_baseline(self, job_name: str) -> dict:
        """Load the most recent schema baseline for a job."""
        path = self.schema_path / f"{job_name}_latest.json"
        if path.exists():
            with open(path) as f:
                return json.load(f).get("schema", {})
        return {}

    def save_report(self, job_name: str, date: str, report: dict) -> Path:
        """Persist an ASPIS analysis report as JSON."""
        fname = f"{job_name}_{date}_{datetime.utcnow().strftime('%H%M%S')}.json"
        path = self.reports_path / fname
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info(f"Report saved: {path}")
        return path

    def list_reports(self, job_name: str | None = None) -> list[dict]:
        """List all saved reports, optionally filtered by job name."""
        reports = []
        for p in sorted(self.reports_path.glob("*.json"), reverse=True):
            if job_name and not p.name.startswith(job_name):
                continue
            reports.append({"file": str(p), "name": p.stem, "size_kb": p.stat().st_size // 1024})
        return reports

    def get_latest_report(self, job_name: str) -> dict | None:
        """Return the most recent report for a job."""
        reports = self.list_reports(job_name)
        if not reports:
            return None
        with open(reports[0]["file"]) as f:
            return json.load(f)

    def all_job_names(self) -> list[str]:
        """Return all job names that have stored metrics."""
        return [p.stem for p in self.metrics_path.glob("*.parquet")]
