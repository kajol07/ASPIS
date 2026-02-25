"""
Skew Predictor — XGBoost model that predicts join skew probability
from Cosmos job execution features.

Feature vector:
  [shuffle_gb, max_vertex_duration_mins, cardinality_ratio,
   is_known_skew_key, row_count_millions, duration_per_gb]

Training: synthetic data generated from known skew patterns.
In production: replace with model trained on your job history.
"""

from __future__ import annotations
import numpy as np
from loguru import logger

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    logger.warning("xgboost not installed — using rule-based skew heuristic")


class SkewPredictor:
    """
    XGBoost-based join skew predictor.
    Falls back to a deterministic heuristic if XGBoost is unavailable.
    """

    def __init__(self):
        self._model = None
        if XGB_AVAILABLE:
            self._model = self._build_and_train()

    def predict_proba(self, features: np.ndarray) -> float:
        """
        Predict probability of join skew.

        Args:
            features: Feature vector of shape (6,)
                [shuffle_gb, max_duration_mins, cardinality_ratio,
                 is_known_key, row_millions, duration_per_gb]

        Returns:
            Skew probability in [0, 1]
        """
        if self._model is not None and XGB_AVAILABLE:
            x = features.reshape(1, -1)
            prob = float(self._model.predict_proba(x)[0, 1])
            return min(max(prob, 0.0), 1.0)
        return self._heuristic(features)

    # ── Model construction ─────────────────────────────────────────────────

    def _build_and_train(self):
        """Build and train XGBoost on synthetic skew patterns."""
        X, y = self._generate_training_data(n=2000, seed=0)
        model = xgb.XGBClassifier(
            n_estimators=120,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        )
        model.fit(X, y)
        logger.debug("SkewPredictor: XGBoost model trained on synthetic data")
        return model

    @staticmethod
    def _generate_training_data(n: int = 2000, seed: int = 0):
        """
        Generate synthetic training data.
        High-skew: large shuffle_gb + long vertex + high is_known_key.
        """
        rng = np.random.default_rng(seed)

        # High-skew examples
        n_pos = n // 2
        X_pos = np.column_stack([
            rng.uniform(80, 250, n_pos),          # shuffle_gb
            rng.uniform(20, 90, n_pos),            # max_duration_mins
            rng.uniform(0.0001, 0.01, n_pos),      # cardinality_ratio (very low = skew)
            rng.choice([0.0, 1.0], n_pos, p=[0.2, 0.8]),  # is_known_key
            rng.uniform(50, 500, n_pos),           # row_millions
            rng.uniform(0.5, 5.0, n_pos),          # duration_per_gb
        ])
        y_pos = np.ones(n_pos)

        # Low-skew examples
        n_neg = n - n_pos
        X_neg = np.column_stack([
            rng.uniform(1, 40, n_neg),
            rng.uniform(1, 15, n_neg),
            rng.uniform(0.05, 0.5, n_neg),
            rng.choice([0.0, 1.0], n_neg, p=[0.7, 0.3]),
            rng.uniform(0.5, 20, n_neg),
            rng.uniform(0.05, 0.5, n_neg),
        ])
        y_neg = np.zeros(n_neg)

        X = np.vstack([X_pos, X_neg]).astype(np.float32)
        y = np.concatenate([y_pos, y_neg])
        idx = rng.permutation(len(y))
        return X[idx], y[idx]

    @staticmethod
    def _heuristic(features: np.ndarray) -> float:
        """
        Rule-based fallback. Combines shuffle size, duration, and known-key flags.
        """
        shuffle_gb, duration_mins, cardinality_ratio, is_known_key, row_millions, _ = features
        score = 0.0
        if shuffle_gb > 100:
            score += 0.35
        if duration_mins > 30:
            score += 0.30
        if cardinality_ratio < 0.01:
            score += 0.20
        if is_known_key > 0.5:
            score += 0.15
        return min(score, 1.0)
