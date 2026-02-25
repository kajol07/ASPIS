"""
Tests for SchemaAgent and SchemaEmbedder.
"""

import pytest
from aspis.agents.schema_agent import SchemaAgent
from aspis.models.schema_embedder import SchemaEmbedder


BASE_SCHEMA = {
    "auction_id_64": "long",
    "ad_slot_position": "int",
    "revenue_usd": "double",
    "campaign_type": "string",
}

DRIFTED_SCHEMA = {
    "auction_id_64": "long",
    "slot_position": "int",          # renamed
    "revenue_usd": "float",          # type demotion
    "campaign_type": "string",
}


@pytest.fixture
def telemetry_with_drift():
    return {
        "schema": DRIFTED_SCHEMA,
        "prev_schema": BASE_SCHEMA,
        "metrics": [],
        "logical_plan": "",
    }


@pytest.fixture
def telemetry_no_change():
    return {
        "schema": BASE_SCHEMA,
        "prev_schema": BASE_SCHEMA,
        "metrics": [],
        "logical_plan": "",
    }


@pytest.fixture
def telemetry_no_baseline():
    return {
        "schema": BASE_SCHEMA,
        "prev_schema": {},
        "metrics": [],
        "logical_plan": "",
    }


class TestSchemaEmbedder:

    def test_similarity_same_field(self):
        emb = SchemaEmbedder()
        sim = emb.similarity("auction_id_64", "auction_id_64")
        assert sim >= 0.99

    def test_similarity_rename_detected(self):
        emb = SchemaEmbedder()
        sim = emb.similarity("ad_slot_position", "slot_position")
        # Should be high — both contain "slot" and "position"
        assert sim >= 0.5

    def test_similarity_unrelated_fields_is_low(self):
        emb = SchemaEmbedder()
        sim = emb.similarity("revenue_usd", "auction_id_64")
        assert sim < 0.85

    def test_find_best_match_finds_rename(self):
        emb = SchemaEmbedder()
        result = emb.find_best_match("ad_slot_position", ["slot_position", "campaign_id", "user_id"])
        assert result is not None
        assert result["match"] == "slot_position"

    def test_find_best_match_returns_none_below_threshold(self):
        emb = SchemaEmbedder()
        result = emb.find_best_match("revenue_usd", ["campaign_type", "device_type"], threshold=0.99)
        assert result is None

    def test_type_classification_safe_promotion(self):
        emb = SchemaEmbedder()
        assert emb.classify_type_change("int", "long") == "safe_promotion"

    def test_type_classification_breaking_demotion(self):
        emb = SchemaEmbedder()
        assert emb.classify_type_change("double", "float") == "breaking_demotion"

    def test_type_classification_no_change(self):
        emb = SchemaEmbedder()
        assert emb.classify_type_change("string", "string") == "no_change"

    def test_char_ngram_similarity_exact(self):
        sim = SchemaEmbedder._char_ngram_similarity("hello", "hello")
        assert sim == 1.0

    def test_char_ngram_similarity_partial(self):
        sim = SchemaEmbedder._char_ngram_similarity("ad_slot_position", "slot_position")
        assert 0.3 < sim < 1.0


class TestSchemaAgent:

    def test_detects_rename(self, telemetry_with_drift):
        agent = SchemaAgent()
        result = agent.analyze(telemetry_with_drift)
        messages = " ".join(f["message"] for f in result["findings"])
        # Should mention rename or semantic similarity
        assert any(kw in messages.lower() for kw in ["rename", "→", "similar", "dropped"])

    def test_detects_type_change(self, telemetry_with_drift):
        agent = SchemaAgent()
        result = agent.analyze(telemetry_with_drift)
        messages = " ".join(f["message"] for f in result["findings"])
        assert any(kw in messages.lower() for kw in ["type", "double", "float", "demotion", "changed"])

    def test_no_drift_returns_ok(self, telemetry_no_change):
        agent = SchemaAgent()
        result = agent.analyze(telemetry_no_change)
        severities = {f["severity"] for f in result["findings"]}
        assert "critical" not in severities

    def test_no_baseline_returns_info(self, telemetry_no_baseline):
        agent = SchemaAgent()
        result = agent.analyze(telemetry_no_baseline)
        assert result["findings"][0]["severity"] == "info"

    def test_returns_schema_changes_list(self, telemetry_with_drift):
        agent = SchemaAgent()
        result = agent.analyze(telemetry_with_drift)
        assert "schema_changes" in result
        assert isinstance(result["schema_changes"], list)
