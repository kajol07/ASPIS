"""
Skew Agent — Detects join skew risk in Cosmos/SCOPE jobs using an XGBoost model.

Inputs from telemetry:
  - Column cardinality estimates
  - Shuffle byte metrics per vertex
  - Historical join durations
  - Logical plan join columns

Output:
  - Skew probability per join column
  - Severity classification
  - Recommended fix (repartition / broadcast hint)
"""

from __future__ import annotations
import numpy as np
from loguru import logger
from typing import Any

from aspis.models.skew_predictor import SkewPredictor


# Known high-cardinality join keys in ad-tech Cosmos pipelines
HIGH_CARDINALITY_KEYS = {
    "auction_id_64", "request_id", "user_id", "session_id",
    "impression_id", "click_id", "campaign_id"
}

# Low-cardinality dimension table keys (broadcast candidates)
BROADCAST_CANDIDATES = {
    "campaign_type", "country_code", "ad_format", "channel", "device_type"
}


class SkewAgent:
    """
    AI agent for detecting join skew in Cosmos SCOPE jobs.
    Uses XGBoost trained on historical shuffle metrics.
    """

    def __init__(self):
        self.model = SkewPredictor()

    def analyze(self, telemetry: dict[str, Any]) -> dict[str, Any]:
        """
        Analyze job telemetry for join skew patterns.

        Args:
            telemetry: Telemetry dict with 'metrics' and 'logical_plan'

        Returns:
            Dict with 'findings' list and 'skew_details'
        """
        metrics = telemetry.get("metrics", [])
        logical_plan = telemetry.get("logical_plan", "")
        schema = telemetry.get("schema", {})

        if not metrics:
            return {"findings": [], "skew_details": []}

        findings = []
        skew_details = []

        # Extract join columns from logical plan / schema
        join_columns = self._extract_join_columns(logical_plan, schema)

        for col in join_columns:
            features = self._extract_features(col, metrics)
            prob = self.model.predict_proba(features)
            severity = self._classify_severity(prob)

            detail = {
                "column": col,
                "skew_probability": round(prob, 4),
                "severity": severity,
                "recommendation": self._get_recommendation(col, prob),
                "fix": self._generate_fix(col, prob),
            }
            skew_details.append(detail)

            if severity in ("critical", "warning"):
                findings.append({
                    "module": "Skew Agent",
                    "severity": severity,
                    "message": (
                        f"Join skew detected on '{col}' "
                        f"(probability: {prob:.0%}). "
                        f"{detail['recommendation']}"
                    ),
                    "impact": self._estimate_impact(prob, metrics),
                })

        if not findings:
            findings.append({
                "module": "Skew Agent",
                "severity": "ok",
                "message": "No significant join skew detected.",
                "impact": "—",
            })

        logger.debug(f"SkewAgent: analyzed {len(join_columns)} join columns, "
                     f"{len([f for f in findings if f['severity'] != 'ok'])} issues")

        return {"findings": findings, "skew_details": skew_details}

    def _extract_join_columns(self, logical_plan: str, schema: dict) -> list[str]:
        """Extract join columns from the logical plan and schema."""
        cols = []
        plan_lower = logical_plan.lower()

        # Check logical plan for JOIN ... ON <column>
        import re
        joins = re.findall(r"join\s+\w+\s+on\s+(\w+)", plan_lower)
        cols.extend(joins)

        # Add schema columns that are known skew-prone keys
        for col in schema.keys():
            if col in HIGH_CARDINALITY_KEYS and col not in cols:
                cols.append(col)

        # Always include auction_id_64 if in schema (ad-tech specific)
        if "auction_id_64" in schema and "auction_id_64" not in cols:
            cols.append("auction_id_64")

        return cols if cols else list(HIGH_CARDINALITY_KEYS)[:3]

    def _extract_features(self, column: str, metrics: list[dict]) -> np.ndarray:
        """
        Build feature vector for XGBoost skew prediction.
        Features: [shuffle_gb, max_vertex_duration_mins, cardinality_ratio,
                   is_known_skew_key, row_count_millions, distinct_count_ratio]
        """
        shuffle_bytes = np.mean([m.get("shuffle_bytes", 0) for m in metrics])
        shuffle_gb = shuffle_bytes / 1e9

        max_duration = max((m.get("vertex_duration_secs", 60) for m in metrics), default=60)
        max_duration_mins = max_duration / 60

        row_count = np.mean([m.get("row_count", 1_000_000) for m in metrics])
        distinct = np.mean([m.get("distinct_count", 100_000) for m in metrics])
        cardinality_ratio = distinct / max(row_count, 1)

        is_known_key = 1.0 if column in HIGH_CARDINALITY_KEYS else 0.0
        row_millions = row_count / 1e6

        return np.array([
            shuffle_gb,
            max_duration_mins,
            cardinality_ratio,
            is_known_key,
            row_millions,
            max_duration_mins / max(shuffle_gb, 0.01),
        ], dtype=np.float32)

    @staticmethod
    def _classify_severity(prob: float) -> str:
        if prob >= 0.85:
            return "critical"
        elif prob >= 0.60:
            return "warning"
        return "ok"

    @staticmethod
    def _get_recommendation(column: str, prob: float) -> str:
        if column in BROADCAST_CANDIDATES:
            return f"Broadcast '{column}' (dimension table). Expected 3-5× speedup."
        if prob >= 0.85:
            return (f"Apply salting on '{column}' with 8 buckets, or use "
                    f"DISTRIBUTEBY hint in SCOPE query.")
        return f"Consider DISTRIBUTE ON '{column}' to balance vertex load."

    @staticmethod
    def _generate_fix(column: str, prob: float) -> str:
        """Generate SCOPE-syntax fix snippet."""
        if column in BROADCAST_CANDIDATES:
            return (
                f"// ASPIS Auto-Fix: Broadcast small dimension table\n"
                f"// Add BROADCASTJOIN hint for '{column}'\n"
                f"@right = SELECT * FROM DimensionTable\n"
                f"    BROADCASTJOIN;\n\n"
                f"@result = SELECT l.*, r.*\n"
                f"    FROM FactTable AS l\n"
                f"    JOIN @right AS r ON l.{column} == r.{column};"
            )
        return (
            f"// ASPIS Auto-Fix: Repartition on '{column}' to reduce skew\n"
            f"@repartitioned = SELECT *\n"
            f"    FROM InputTable\n"
            f"    DISTRIBUTEBY {column} INTO 400 BUCKETS;\n\n"
            f"@result = SELECT l.*, r.*\n"
            f"    FROM @repartitioned AS l\n"
            f"    JOIN DimensionTable AS r ON l.{column} == r.{column};"
        )

    @staticmethod
    def _estimate_impact(prob: float, metrics: list[dict]) -> str:
        avg_runtime = np.mean([m.get("vertex_duration_secs", 600) for m in metrics]) / 60
        if prob >= 0.85:
            return f"~{avg_runtime:.0f}→{avg_runtime * 0.3:.0f} min"
        return f"~{avg_runtime * 0.6:.0f} min saved"
