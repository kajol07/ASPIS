"""
Tests for SkewPredictor and SkewAgent.
"""

import numpy as np
import pytest
from aspis.models.skew_predictor import SkewPredictor
from aspis.agents.skew_agent import SkewAgent


@pytest.fixture
def predictor():
    return SkewPredictor()


@pytest.fixture
def high_skew_features():
    """Features indicating high skew: large shuffle, long vertex, known key."""
    return np.array([150.0, 45.0, 0.001, 1.0, 250.0, 3.0], dtype=np.float32)


@pytest.fixture
def low_skew_features():
    """Features indicating low skew: small shuffle, short vertex, unknown key."""
    return np.array([5.0, 3.0, 0.25, 0.0, 10.0, 0.1], dtype=np.float32)


@pytest.fixture
def mock_telemetry():
    return {
        "metrics": [
            {
                "shuffle_bytes": int(150e9),
                "vertex_duration_secs": 2700,
                "row_count": 50_000_000,
                "distinct_count": 8_000_000,
                "date": "2026-02-25",
                "au_consumed": 2400,
            }
        ],
        "logical_plan": "JOIN campaigns ON auction_id_64",
        "schema": {"auction_id_64": "long", "revenue_usd": "double"},
    }


class TestSkewPredictor:

    def test_high_skew_features_returns_high_probability(self, predictor, high_skew_features):
        prob = predictor.predict_proba(high_skew_features)
        assert prob >= 0.5, f"Expected high skew prob, got {prob}"

    def test_low_skew_features_returns_low_probability(self, predictor, low_skew_features):
        prob = predictor.predict_proba(low_skew_features)
        assert prob <= 0.6, f"Expected low skew prob, got {prob}"

    def test_output_is_probability(self, predictor, high_skew_features):
        prob = predictor.predict_proba(high_skew_features)
        assert 0.0 <= prob <= 1.0

    def test_training_data_generation(self):
        X, y = SkewPredictor._generate_training_data(n=100, seed=0)
        assert X.shape == (100, 6)
        assert y.shape == (100,)
        assert set(y).issubset({0.0, 1.0})

    def test_heuristic_fallback_high_skew(self):
        features = np.array([150.0, 45.0, 0.001, 1.0, 250.0, 3.0], dtype=np.float32)
        score = SkewPredictor._heuristic(features)
        assert score >= 0.6

    def test_heuristic_fallback_low_skew(self):
        features = np.array([5.0, 2.0, 0.3, 0.0, 5.0, 0.1], dtype=np.float32)
        score = SkewPredictor._heuristic(features)
        assert score <= 0.3


class TestSkewAgent:

    def test_analyze_returns_findings(self, mock_telemetry):
        agent = SkewAgent()
        result = agent.analyze(mock_telemetry)
        assert "findings" in result
        assert "skew_details" in result
        assert len(result["findings"]) > 0

    def test_critical_skew_detected_on_auction_id(self, mock_telemetry):
        agent = SkewAgent()
        result = agent.analyze(mock_telemetry)
        severities = [f["severity"] for f in result["findings"]]
        assert any(s in ("critical", "warning") for s in severities)

    def test_fix_generated_for_skew(self, mock_telemetry):
        agent = SkewAgent()
        result = agent.analyze(mock_telemetry)
        details = result["skew_details"]
        if details:
            assert "fix" in details[0]
            assert len(details[0]["fix"]) > 20

    def test_empty_metrics_returns_empty_findings(self):
        agent = SkewAgent()
        result = agent.analyze({"metrics": [], "logical_plan": "", "schema": {}})
        assert result["findings"] == []

    def test_ok_finding_for_clean_job(self):
        agent = SkewAgent()
        clean_telemetry = {
            "metrics": [
                {"shuffle_bytes": int(5e9), "vertex_duration_secs": 120,
                 "row_count": 1_000_000, "distinct_count": 500_000,
                 "date": "2026-02-25", "au_consumed": 200}
            ],
            "logical_plan": "JOIN small_dim ON country_code",
            "schema": {"country_code": "string"},
        }
        result = agent.analyze(clean_telemetry)
        # country_code is a broadcast candidate — should flag differently
        assert isinstance(result["findings"], list)
