"""
Cosmos Job Simulator — Generates realistic synthetic telemetry for demo and testing.

Simulates:
  - A Cosmos SCOPE job (AdSelectionPipeline) with configurable skew
  - Multi-vertex execution metrics
  - Schema snapshots (current + previous for drift detection)
  - Logical plan snippets (for LLM optimizer)
  - Time-series metric data (for Prophet/IsolationForest drift detection)
"""

from __future__ import annotations
import random
import math
import numpy as np
from datetime import datetime, timedelta
from typing import Any


# ── Realistic schema for an ad-tech Cosmos pipeline ──────────────────────────
BASE_SCHEMA = {
    "auction_id_64":     "long",
    "request_id":        "string",
    "user_id":           "long",
    "ad_slot_position":  "int",       # will be "renamed" in drift scenario
    "campaign_id":       "long",
    "campaign_type":     "string",
    "country_code":      "string",
    "impression_count":  "long",
    "click_count":       "long",
    "revenue_usd":       "double",
    "quick_back_rate":   "double",
    "fill_rate":         "double",
    "null_rate":         "double",
    "device_type":       "string",
    "ad_format":         "string",
    "row_count":         "long",
}

DRIFTED_SCHEMA = {
    **{k: v for k, v in BASE_SCHEMA.items() if k != "ad_slot_position"},
    "slot_position":     "int",       # renamed from ad_slot_position
    "revenue_usd":       "float",     # type changed: double → float
}

SCOPE_LOGICAL_PLAN = """
// SCOPE Logical Plan — AdSelectionPipeline
@impressions =
    EXTRACT auction_id_64 : long,
            request_id : string,
            user_id : long,
            ad_slot_position : int,
            impression_count : long,
            revenue_usd : double,
            quick_back_rate : double
    FROM @input_path
    USING Extractors.SStream();

@campaigns =
    EXTRACT campaign_id : long,
            campaign_type : string,
            country_code : string,
            fill_rate : double
    FROM @dim_path
    USING Extractors.SStream();

@joined =
    SELECT i.*, c.campaign_type, c.country_code
    FROM @impressions AS i
    JOIN @campaigns AS c
    ON i.auction_id_64 == c.campaign_id;

@result =
    SELECT *,
           impression_count * revenue_usd AS weighted_revenue
    FROM @joined
    WHERE quick_back_rate < 0.8;

OUTPUT @result
    TO @output_path
    USING Outputters.SStream();
"""


class CosmosJobSimulator:
    """
    Generates realistic synthetic Cosmos job telemetry for ASPIS demos.
    """

    def generate_skewed_job(
        self,
        job_name: str = "AdSelectionPipeline",
        date: str = "2026-02-25",
        skew_factor: float = 0.85,
        drift: bool = True,
        metric_anomaly: bool = True,
        seed: int = 42,
    ) -> dict[str, Any]:
        """
        Generate synthetic telemetry for a skewed Cosmos SCOPE job.

        Args:
            job_name: Job name
            date: Partition date
            skew_factor: How skewed the join is (0-1, higher = more skewed)
            drift: Whether to inject schema drift
            metric_anomaly: Whether to inject metric anomaly
            seed: Random seed for reproducibility

        Returns:
            Telemetry dict ready for ASPISOrchestrator.analyze()
        """
        rng = np.random.default_rng(seed)
        random.seed(seed)

        metrics = self._generate_metrics(rng, date, skew_factor, metric_anomaly)
        schema = DRIFTED_SCHEMA if drift else BASE_SCHEMA
        prev_schema = BASE_SCHEMA

        return {
            "job_name": job_name,
            "date": date,
            "metrics": metrics,
            "schema": schema,
            "prev_schema": prev_schema,
            "logical_plan": SCOPE_LOGICAL_PLAN,
            "metadata": {
                "vc": "cosmos09/cosmosadmin",
                "priority": 1000,
                "au_limit": 2400,
                "submitted_at": datetime.utcnow().isoformat(),
            },
        }

    def generate_healthy_job(
        self,
        job_name: str = "AdSelectionPipeline",
        date: str = "2026-02-25",
        seed: int = 99,
    ) -> dict[str, Any]:
        """Generate telemetry for a healthy, well-performing job (no issues)."""
        rng = np.random.default_rng(seed)
        return {
            "job_name": job_name,
            "date": date,
            "metrics": self._generate_metrics(rng, date, skew_factor=0.1, metric_anomaly=False),
            "schema": BASE_SCHEMA,
            "prev_schema": BASE_SCHEMA,
            "logical_plan": SCOPE_LOGICAL_PLAN,
            "metadata": {"vc": "cosmos09/cosmosadmin", "priority": 1000, "au_limit": 800},
        }

    # ── Private helpers ────────────────────────────────────────────────────

    def _generate_metrics(
        self,
        rng: np.random.Generator,
        date: str,
        skew_factor: float,
        metric_anomaly: bool,
        n_days: int = 30,
    ) -> list[dict]:
        """Generate time-series metric data for the past n_days."""
        base_date = datetime.strptime(date, "%Y-%m-%d")
        metrics = []

        for i in range(n_days):
            ts = base_date - timedelta(days=(n_days - 1 - i))
            is_today = i == n_days - 1

            # Simulate normal business metrics with realistic seasonality
            day_of_week = ts.weekday()
            weekend_factor = 0.75 if day_of_week >= 5 else 1.0

            impressions = int(rng.normal(50_000_000, 2_000_000) * weekend_factor)
            clicks = int(impressions * rng.uniform(0.02, 0.04))
            revenue = float(rng.normal(125_000, 5_000) * weekend_factor)
            qbr = float(rng.normal(0.42, 0.03))
            fill_rate = float(rng.normal(0.88, 0.02))
            null_rate = float(rng.uniform(0.001, 0.005))

            # Inject anomaly on the last day (today)
            if is_today and metric_anomaly:
                qbr *= 0.66          # QuickBackRate drops 34%
                revenue *= 1.28      # Revenue spike (suspicious)
                null_rate *= 8.0     # Null injection

            # Shuffle / skew metrics
            shuffle_bytes = int(rng.normal(80e9, 5e9) * (1 + skew_factor * 2))
            max_vertex_secs = float(rng.normal(600, 60) * (1 + skew_factor * 3))

            # Inject severe skew today
            if is_today and skew_factor > 0.7:
                shuffle_bytes = int(shuffle_bytes * 3.5)
                max_vertex_secs *= 4.5   # 45-min vertex

            metrics.append({
                "date": ts.strftime("%Y-%m-%d"),
                "impression_count": impressions,
                "click_count": clicks,
                "revenue_usd": round(revenue, 2),
                "quick_back_rate": round(max(0.0, min(1.0, qbr)), 4),
                "fill_rate": round(max(0.0, min(1.0, fill_rate)), 4),
                "null_rate": round(max(0.0, null_rate), 5),
                "row_count": impressions,
                "shuffle_bytes": shuffle_bytes,
                "vertex_duration_secs": round(max_vertex_secs, 1),
                "distinct_count": int(rng.normal(8_000_000, 500_000)),
                "au_consumed": int(rng.normal(800, 100)),
            })

        return metrics
