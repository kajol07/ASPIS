"""
Drift Detector — Multi-model anomaly detection for Cosmos pipeline metrics.

Models:
  1. IsolationForest — multivariate anomaly detection across all metrics
  2. Rolling Z-Score — rapid univariate spike detection (no training needed)
  3. Prophet — seasonal decomposition for trend-aware drift (optional, slower)

Business impact scoring included.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from loguru import logger
from typing import Any

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


# Metrics to monitor for drift
MONITOR_COLUMNS = [
    "impression_count", "click_count", "revenue_usd",
    "quick_back_rate", "fill_rate", "null_rate", "row_count",
]

# Business weights (higher = more critical)
BUSINESS_WEIGHT = {
    "revenue_usd":      1.0,
    "quick_back_rate":  0.95,
    "impression_count": 0.9,
    "fill_rate":        0.85,
    "click_count":      0.8,
    "null_rate":        0.7,
    "row_count":        0.5,
}


class DriftDetector:
    """
    Detects data metric drift using IsolationForest + rolling z-score.
    Returns anomaly flags + business impact scores.
    """

    def __init__(self, contamination: float = 0.05, zscore_threshold: float = 3.0):
        self.contamination = contamination
        self.zscore_threshold = zscore_threshold
        self._iso_model: IsolationForest | None = None
        self._scaler = StandardScaler()

    def detect(self, metrics: list[dict]) -> dict[str, Any]:
        """
        Run full drift detection on time-series metrics.

        Args:
            metrics: Time-ordered list of metric dicts

        Returns:
            Dict with 'anomalies', 'zscore_flags', 'business_impact_score'
        """
        df = pd.DataFrame(metrics)
        available_cols = [c for c in MONITOR_COLUMNS if c in df.columns]

        if len(df) < 5 or not available_cols:
            return {"anomalies": [], "zscore_flags": {}, "business_impact_score": 0.0}

        feature_df = df[available_cols].fillna(0).astype(float)

        # ── IsolationForest ─────────────────────────────────────────────
        iso_anomalies = self._run_isolation_forest(feature_df)

        # ── Rolling Z-Score ─────────────────────────────────────────────
        zscore_flags = self._rolling_zscore(feature_df)

        # ── Business impact scoring ─────────────────────────────────────
        flagged_cols = set(zscore_flags.keys())
        if iso_anomalies:
            flagged_cols.update(available_cols)  # IsoForest flags all cols

        impact = sum(BUSINESS_WEIGHT.get(col, 0.5) for col in flagged_cols)
        impact_score = min(impact / max(len(available_cols), 1), 1.0)

        return {
            "anomalies": iso_anomalies,
            "zscore_flags": zscore_flags,
            "business_impact_score": round(impact_score, 4),
            "flagged_metrics": list(flagged_cols),
        }

    def _run_isolation_forest(self, df: pd.DataFrame) -> list[int]:
        """Return indices of anomalous rows detected by IsolationForest."""
        try:
            X = self._scaler.fit_transform(df)
            model = IsolationForest(
                contamination=self.contamination,
                random_state=42,
                n_estimators=100,
            )
            labels = model.fit_predict(X)   # -1 = anomaly, 1 = normal
            return [int(i) for i, lbl in enumerate(labels) if lbl == -1]
        except Exception as e:
            logger.warning(f"IsolationForest failed: {e}")
            return []

    def detect_multivariate(self, df: pd.DataFrame) -> list[int]:
        """Run IsolationForest on a pre-filtered numeric DataFrame. Returns anomaly row indices."""
        return self._run_isolation_forest(df.fillna(0).astype(float))

    def _rolling_zscore(self, df: pd.DataFrame, window: int = 7) -> dict[str, dict]:
        """
        Detect latest-point drift using rolling z-score.
        Returns metrics where the last value deviates > threshold std devs.
        """
        flags = {}
        for col in df.columns:
            series = df[col]
            if len(series) < window:
                continue
            rolling_mean = series.iloc[:-1].rolling(window=window, min_periods=3).mean().iloc[-1]
            rolling_std = series.iloc[:-1].rolling(window=window, min_periods=3).std().iloc[-1]
            if rolling_std is None or rolling_std == 0:
                continue
            latest = series.iloc[-1]
            z = (latest - rolling_mean) / rolling_std
            if abs(z) >= self.zscore_threshold:
                pct_change = ((latest - rolling_mean) / max(abs(rolling_mean), 1e-9)) * 100
                flags[col] = {
                    "z_score": round(float(z), 3),
                    "pct_change": round(float(pct_change), 2),
                    "direction": "spike" if z > 0 else "drop",
                    "latest": round(float(latest), 4),
                    "expected": round(float(rolling_mean), 4),
                }
        return flags
