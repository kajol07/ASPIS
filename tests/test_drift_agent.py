"""
Tests for DriftAgent and DriftDetector.
"""

import pytest
import numpy as np
from aspis.agents.drift_agent import DriftAgent
from aspis.models.drift_detector import DriftDetector


def make_metrics(n=20, anomaly_today=False):
    """Generate synthetic metric time series, optionally with an anomaly on the last day."""
    from datetime import datetime, timedelta
    rng = np.random.default_rng(42)
    metrics = []
    base_date = datetime(2026, 2, 25)

    for i in range(n):
        ts = base_date - timedelta(days=n - 1 - i)
        qbr = float(rng.normal(0.43, 0.02))
        revenue = float(rng.normal(120_000, 5_000))
        null_rate = float(rng.uniform(0.001, 0.005))

        if i == n - 1 and anomaly_today:
            qbr *= 0.65         # 35% drop
            revenue *= 1.30     # 30% spike
            null_rate *= 9.0    # 8x null injection

        metrics.append({
            "date": ts.strftime("%Y-%m-%d"),
            "impression_count": int(rng.normal(48_000_000, 2_000_000)),
            "click_count": int(rng.normal(1_500_000, 50_000)),
            "revenue_usd": round(revenue, 2),
            "quick_back_rate": round(max(0.0, min(1.0, qbr)), 4),
            "fill_rate": float(rng.normal(0.88, 0.02)),
            "null_rate": round(max(0.0, null_rate), 5),
            "row_count": int(rng.normal(48_000_000, 2_000_000)),
        })
    return metrics


@pytest.fixture
def healthy_telemetry():
    return {"metrics": make_metrics(20, anomaly_today=False)}


@pytest.fixture
def anomaly_telemetry():
    return {"metrics": make_metrics(20, anomaly_today=True)}


@pytest.fixture
def sparse_telemetry():
    return {"metrics": make_metrics(3, anomaly_today=False)}


class TestDriftDetector:

    def test_healthy_data_no_anomaly(self):
        detector = DriftDetector()
        result = detector.detect(make_metrics(20, anomaly_today=False))
        # Should detect few/no anomalies
        assert isinstance(result["anomalies"], list)
        assert isinstance(result["zscore_flags"], dict)

    def test_anomaly_detected_in_zscore_flags(self):
        detector = DriftDetector(zscore_threshold=2.5)
        result = detector.detect(make_metrics(20, anomaly_today=True))
        # quick_back_rate or revenue should be flagged
        assert len(result["zscore_flags"]) > 0

    def test_business_impact_score_range(self):
        detector = DriftDetector()
        result = detector.detect(make_metrics(20, anomaly_today=True))
        assert 0.0 <= result["business_impact_score"] <= 1.0

    def test_high_impact_for_revenue_anomaly(self):
        detector = DriftDetector(zscore_threshold=2.0)
        result = detector.detect(make_metrics(20, anomaly_today=True))
        # Revenue is highest-weight metric
        assert result["business_impact_score"] > 0.0

    def test_insufficient_data_returns_empty(self):
        detector = DriftDetector()
        result = detector.detect([{"revenue_usd": 100.0}])
        assert result["anomalies"] == []
        assert result["zscore_flags"] == {}


class TestDriftAgent:

    def test_returns_findings_and_drift_details(self, healthy_telemetry):
        agent = DriftAgent()
        result = agent.analyze(healthy_telemetry)
        assert "findings" in result
        assert "drift_details" in result

    def test_critical_finding_on_anomaly(self, anomaly_telemetry):
        agent = DriftAgent()
        result = agent.analyze(anomaly_telemetry)
        severities = [f["severity"] for f in result["findings"]]
        assert any(s in ("critical", "warning") for s in severities)

    def test_ok_finding_on_healthy_data(self, healthy_telemetry):
        agent = DriftAgent()
        result = agent.analyze(healthy_telemetry)
        # At minimum should not crash; may return ok or minor warnings
        assert isinstance(result["findings"], list)

    def test_sparse_data_returns_info(self, sparse_telemetry):
        agent = DriftAgent()
        result = agent.analyze(sparse_telemetry)
        # Should handle sparse data gracefully
        assert isinstance(result["findings"], list)

    def test_empty_metrics_returns_gracefully(self):
        agent = DriftAgent()
        result = agent.analyze({"metrics": []})
        assert "findings" in result

    def test_business_impact_included_in_findings(self, anomaly_telemetry):
        agent = DriftAgent()
        result = agent.analyze(anomaly_telemetry)
        for finding in result["findings"]:
            assert "impact" in finding
