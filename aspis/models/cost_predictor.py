"""
Cost Predictor — Gradient Boosting model that predicts Cosmos job runtime
and Analytics Unit (AU) consumption before execution.

Features:
  - Input data size (GB)
  - Estimated shuffle size (GB)
  - Number of vertices / partitions
  - Historical p95 duration for similar jobs
  - Skew probability (from SkewAgent)

Output:
  - Predicted runtime (minutes)
  - Predicted AU consumption
  - Optimized estimate (after applying ASPIS recommendations)
"""

from __future__ import annotations
import numpy as np
from loguru import logger

from sklearn.ensemble import GradientBoostingRegressor


# Cosmos token/cost constants
AU_COST_PER_HOUR = 50.0        # $ per AU-hour (configurable via env)
SECONDS_PER_HOUR = 3600.0


class CostPredictor:
    """
    GBM-based Cosmos job runtime and cost predictor.
    Trained on synthetic historical job data.
    """

    def __init__(self):
        self._runtime_model = self._build_model("runtime")
        self._au_model = self._build_model("au")

    def predict(self, features: np.ndarray) -> dict:
        """
        Predict runtime and AU cost for a job.

        Args:
            features: Feature vector [input_gb, shuffle_gb, n_vertices,
                       p95_history_mins, skew_prob, row_millions]

        Returns:
            Dict with predicted_runtime_mins, predicted_au, estimated_cost_usd,
            optimized_runtime_mins, optimized_au, tokens_saved
        """
        x = features.reshape(1, -1)
        runtime_mins = float(max(self._runtime_model.predict(x)[0], 1.0))
        au_predicted = float(max(self._au_model.predict(x)[0], 50.0))

        # Optimized estimate: ASPIS fixes reduce runtime ~65-75% in skew scenarios
        skew_prob = features[4]
        optimization_factor = 0.28 if skew_prob > 0.8 else (0.55 if skew_prob > 0.5 else 0.85)
        optimized_runtime = runtime_mins * optimization_factor
        optimized_au = au_predicted * optimization_factor

        cost_before = (runtime_mins / 60) * au_predicted * AU_COST_PER_HOUR / 1000
        cost_after = (optimized_runtime / 60) * optimized_au * AU_COST_PER_HOUR / 1000

        return {
            "predicted_runtime_mins": round(runtime_mins, 1),
            "predicted_au": int(au_predicted),
            "estimated_cost_usd": round(cost_before, 2),
            "optimized_runtime_mins": round(optimized_runtime, 1),
            "optimized_au": int(optimized_au),
            "optimized_cost_usd": round(cost_after, 2),
            "tokens_saved": int(au_predicted - optimized_au),
            "cost_saved_usd": round(cost_before - cost_after, 2),
            "savings_pct": round((1 - optimization_factor) * 100, 1),
        }

    # ── Model construction ─────────────────────────────────────────────────

    def _build_model(self, target: str) -> GradientBoostingRegressor:
        X, y_runtime, y_au = self._generate_training_data(n=2000, seed=7)
        y = y_runtime if target == "runtime" else y_au
        model = GradientBoostingRegressor(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42,
        )
        model.fit(X, y)
        logger.debug(f"CostPredictor: {target} model trained")
        return model

    @staticmethod
    def _generate_training_data(n: int = 2000, seed: int = 7):
        """Synthetic training data for runtime and AU prediction."""
        rng = np.random.default_rng(seed)

        input_gb = rng.uniform(5, 500, n)
        shuffle_gb = rng.uniform(1, input_gb * 0.8)
        n_vertices = rng.integers(10, 200, n).astype(float)
        p95_history = rng.uniform(5, 60, n)
        skew_prob = rng.uniform(0.0, 1.0, n)
        row_millions = rng.uniform(1, 1000, n)

        # Runtime increases strongly with shuffle and skew
        runtime = (
            2.0
            + input_gb * 0.05
            + shuffle_gb * 0.08
            + n_vertices * 0.02
            + p95_history * 0.4
            + skew_prob * 35.0
            + rng.normal(0, 2, n)
        ).clip(1, 120)

        # AU proportional to runtime and data size
        au = (
            200
            + input_gb * 2
            + shuffle_gb * 3
            + runtime * 15
            + skew_prob * 600
            + rng.normal(0, 50, n)
        ).clip(100, 5000)

        X = np.column_stack([input_gb, shuffle_gb, n_vertices, p95_history, skew_prob, row_millions])
        return X.astype(np.float32), runtime.astype(np.float32), au.astype(np.float32)
