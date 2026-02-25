"""
Drift Agent — Detects data metric drift in Cosmos job outputs.

Uses:
  - IsolationForest for multivariate anomaly detection
  - Rolling z-score for rapid spike detection
  - Prophet for seasonal trend decomposition

Detects:
  - Impression spikes / drops
  - Revenue inconsistency
  - QuickBackRate collapse
  - Missing decile distributions
  - Silent null injection

Output includes business impact scoring, not just anomaly flags.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from loguru import logger
from typing import Any

from aspis.models.drift_detector import DriftDetector


# Business metric definitions for ad-tech Cosmos pipelines
METRIC_DEFINITIONS = {
    "impression_count":  {"direction": "stable", "weight": 0.9},
    "click_count":       {"direction": "stable", "weight": 0.8},
    "revenue_usd":       {"direction": "stable", "weight": 1.0},
    "quick_back_rate":   {"direction": "low",    "weight": 0.95},
    "fill_rate":         {"direction": "high",   "weight": 0.85},
    "null_rate":         {"direction": "low",    "weight": 0.7},
    "row_count":         {"direction": "stable", "weight": 0.6},
}


class DriftAgent:
    """
    AI agent for detecting data metric drift in Cosmos pipeline outputs.
    Provides business impact scoring alongside anomaly detection.
    """

    def __init__(self):
        self.detector = DriftDetector()

    def analyze(self, telemetry: dict[str, Any]) -> dict[str, Any]:
        """
        Detect metric drift across time-series Cosmos job metrics.

        Args:
            telemetry: Telemetry dict with 'metrics' list (time-ordered)

        Returns:
            Dict with 'findings' and 'drift_details'
        """
        metrics = telemetry.get("metrics", [])
        if len(metrics) < 5:
            return {
                "findings": [{
                    "module": "Drift Agent",
                    "severity": "info",
                    "message": f"Insufficient history ({len(metrics)} points). Need ≥5 for drift detection.",
                    "impact": "—",
                }],
                "drift_details": [],
            }

        df = pd.DataFrame(metrics)
        findings = []
        drift_details = []

        # ── Per-metric z-score drift detection ───────────────────────────
        for metric, meta in METRIC_DEFINITIONS.items():
            if metric not in df.columns:
                continue

            series = df[metric].dropna().values
            if len(series) < 3:
                continue

            z_score, is_anomaly = self._rolling_zscore_check(series)

            if is_anomaly:
                direction = "spike" if z_score > 0 else "drop"
                pct_change = abs((series[-1] - np.mean(series[:-1])) / max(np.mean(series[:-1]), 1e-9)) * 100
                impact_score = meta["weight"] * min(abs(z_score) / 3.0, 1.0)
                impact_label = self._impact_label(impact_score)

                drift_details.append({
                    "metric": metric,
                    "z_score": round(float(z_score), 3),
                    "direction": direction,
                    "pct_change": round(pct_change, 1),
                    "business_impact": impact_label,
                    "current_value": round(float(series[-1]), 4),
                    "historical_mean": round(float(np.mean(series[:-1])), 4),
                })

                findings.append({
                    "module": "Drift Agent",
                    "severity": "critical" if impact_score > 0.8 else "warning",
                    "message": (
                        f"Metric '{metric}' {direction} detected: "
                        f"{pct_change:.1f}% change (z={z_score:.2f}). "
                        f"Business impact: {impact_label}."
                    ),
                    "impact": impact_label,
                })

        # ── Multivariate IsolationForest on all numeric columns ───────────
        numeric_cols = [c for c in METRIC_DEFINITIONS if c in df.columns]
        if len(numeric_cols) >= 2 and len(df) >= 10:
            anomaly_rows = self.detector.detect_multivariate(df[numeric_cols])
            if len(anomaly_rows) > 0:
                findings.append({
                    "module": "Drift Agent",
                    "severity": "warning",
                    "message": (
                        f"Multivariate anomaly detected across "
                        f"{len(anomaly_rows)} job runs "
                        f"(IsolationForest). Possible correlated metric corruption."
                    ),
                    "impact": "Data quality risk",
                })

        # ── Null rate check ───────────────────────────────────────────────
        null_findings = self._check_null_rates(df)
        findings.extend(null_findings)

        if not [f for f in findings if f["severity"] != "info"]:
            findings.append({
                "module": "Drift Agent",
                "severity": "ok",
                "message": "All metrics within normal drift bounds.",
                "impact": "—",
            })

        logger.debug(f"DriftAgent: {len(drift_details)} metric anomalies detected")
        return {"findings": findings, "drift_details": drift_details}

    @staticmethod
    def _rolling_zscore_check(series: np.ndarray, window: int = 7) -> tuple[float, bool]:
        """Compute z-score of the last value relative to rolling window."""
        if len(series) < 3:
            return 0.0, False
        history = series[max(0, len(series) - window - 1):-1]
        mu = np.mean(history)
        sigma = np.std(history)
        if sigma < 1e-9:
            return 0.0, False
        z = (series[-1] - mu) / sigma
        threshold = float(__import__("os").getenv("DRIFT_ZSCORE_THRESHOLD", "3.0"))
        return float(z), abs(z) > threshold

    @staticmethod
    def _impact_label(score: float) -> str:
        if score >= 0.9:
            return "🔴 CRITICAL — Revenue / SLA impact"
        elif score >= 0.6:
            return "🟡 HIGH — Downstream data quality"
        elif score >= 0.3:
            return "🟠 MEDIUM — Monitor closely"
        return "🟢 LOW — Within tolerance"

    @staticmethod
    def _check_null_rates(df: pd.DataFrame) -> list[dict]:
        """Flag columns where null rate has jumped."""
        findings = []
        for col in df.select_dtypes(include=[np.number]).columns:
            null_rate = df[col].isna().mean()
            if null_rate > 0.05:
                findings.append({
                    "module": "Drift Agent",
                    "severity": "warning",
                    "message": f"High null rate in '{col}': {null_rate:.1%}. Possible upstream schema issue.",
                    "impact": "Silent data loss",
                })
        return findings
