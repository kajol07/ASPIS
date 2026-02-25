"""
Cost Agent — Predicts Cosmos job runtime and token cost BEFORE execution.

Uses a GBM (Gradient Boosting) model trained on:
  - Historical job runtime vs input size, shuffle, complexity
  - AU (Analytics Unit) consumption patterns
  - Vertex parallelism and data skew indicators

Output:
  - Predicted runtime (minutes)
  - Predicted AU-hours
  - Estimated token cost ($)
  - After-optimization estimate
"""

from __future__ import annotations
import numpy as np
import os
from loguru import logger
from typing import Any

from aspis.models.cost_predictor import CostPredictor


# Cosmos token cost config
AU_COST_PER_HOUR = float(os.getenv("COSMOS_TOKEN_COST_PER_AU_HOUR", "50.0"))


class CostAgent:
    """
    AI agent that predicts Cosmos job runtime and cost proactively.
    Surfaces opportunities to reduce cost before the job runs.
    """

    def __init__(self):
        self.model = CostPredictor()

    def analyze(self, telemetry: dict[str, Any]) -> dict[str, Any]:
        """
        Predict runtime and cost for the current Cosmos job.

        Args:
            telemetry: Telemetry dict with 'metrics'

        Returns:
            Dict with 'findings' and 'cost_analysis'
        """
        metrics = telemetry.get("metrics", [])
        if not metrics:
            return {"findings": [], "cost_analysis": {}}

        features = self._extract_features(metrics)

        # Baseline prediction
        predicted_runtime_mins = self.model.predict_runtime(features)
        predicted_au_hours = self.model.predict_au_hours(features)
        predicted_cost = predicted_au_hours * AU_COST_PER_HOUR

        # Optimized prediction (with auto-tuning applied)
        opt_features = self._apply_optimization_features(features)
        optimized_runtime_mins = self.model.predict_runtime(opt_features)
        optimized_au_hours = self.model.predict_au_hours(opt_features)
        optimized_cost = optimized_au_hours * AU_COST_PER_HOUR

        tokens_saved = round(predicted_au_hours - optimized_au_hours, 2)
        cost_saved = round(predicted_cost - optimized_cost, 2)
        time_saved_mins = round(predicted_runtime_mins - optimized_runtime_mins, 1)

        cost_analysis = {
            "predicted_runtime_mins": round(predicted_runtime_mins, 1),
            "optimized_runtime_mins": round(optimized_runtime_mins, 1),
            "predicted_au_hours": round(predicted_au_hours, 2),
            "optimized_au_hours": round(optimized_au_hours, 2),
            "tokens_saved": round(tokens_saved, 2),
            "cost_saved_usd": cost_saved,
            "time_saved_mins": time_saved_mins,
            "savings_pct": round((tokens_saved / max(predicted_au_hours, 0.01)) * 100, 1),
        }

        findings = []

        # Flag high-cost jobs
        if predicted_runtime_mins > 30:
            findings.append({
                "module": "Cost Agent",
                "severity": "warning",
                "message": (
                    f"Predicted runtime: {predicted_runtime_mins:.0f} min "
                    f"({predicted_au_hours:.1f} AU-hours, "
                    f"~${predicted_cost:.0f}). "
                    f"Optimization saves {time_saved_mins:.0f} min and "
                    f"{tokens_saved:.1f} AU-hours."
                ),
                "impact": f"${cost_saved:.0f} savings available",
            })
        elif predicted_runtime_mins > 60:
            findings.append({
                "module": "Cost Agent",
                "severity": "critical",
                "message": (
                    f"Job predicted to run {predicted_runtime_mins:.0f} min. "
                    f"High cost risk: ${predicted_cost:.0f}. "
                    f"Immediate optimization recommended."
                ),
                "impact": f"${cost_saved:.0f} at risk",
            })
        else:
            findings.append({
                "module": "Cost Agent",
                "severity": "ok",
                "message": f"Job cost nominal: {predicted_runtime_mins:.0f} min, {predicted_au_hours:.1f} AU-hours.",
                "impact": "—",
            })

        logger.debug(
            f"CostAgent: {predicted_runtime_mins:.0f}→{optimized_runtime_mins:.0f} min, "
            f"saving {tokens_saved:.2f} AU-hours"
        )
        return {"findings": findings, "cost_analysis": cost_analysis}

    @staticmethod
    def _extract_features(metrics: list[dict]) -> np.ndarray:
        """
        Build feature vector for cost/runtime prediction.
        [input_gb, shuffle_gb, vertex_count, avg_parallelism,
         max_duration_mins, skew_ratio, row_millions]
        """
        input_bytes = np.mean([m.get("input_bytes", 1e9) for m in metrics])
        shuffle_bytes = np.mean([m.get("shuffle_bytes", 5e8) for m in metrics])
        vertex_count = np.mean([m.get("vertex_count", 20) for m in metrics])
        parallelism = np.mean([m.get("parallelism", 50) for m in metrics])
        max_duration = max(m.get("vertex_duration_secs", 600) for m in metrics)
        row_count = np.mean([m.get("row_count", 1_000_000) for m in metrics])

        # Skew ratio: max vertex duration / mean vertex duration
        durations = [m.get("vertex_duration_secs", 600) for m in metrics]
        skew_ratio = max(durations) / max(np.mean(durations), 1)

        return np.array([
            input_bytes / 1e9,
            shuffle_bytes / 1e9,
            vertex_count,
            parallelism,
            max_duration / 60,
            skew_ratio,
            row_count / 1e6,
        ], dtype=np.float32)

    @staticmethod
    def _apply_optimization_features(features: np.ndarray) -> np.ndarray:
        """
        Simulate feature values after applying ASPIS optimizations:
        - Repartitioning reduces skew_ratio by ~70%
        - Better parallelism increases by 20%
        - Shuffle bytes reduced by 30% via broadcast hints
        """
        opt = features.copy()
        opt[1] *= 0.70  # shuffle_gb reduced
        opt[3] *= 1.20  # parallelism increased
        opt[5] *= 0.30  # skew_ratio reduced dramatically
        return opt
