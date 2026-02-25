"""
Schema Embedder — Detects schema renames, type changes, and structural drift
using sentence-transformer embeddings for semantic similarity.

Instead of exact string matching:
  - Embeds column names as semantic vectors
  - Computes cosine similarity between old and new field sets
  - Identifies renames with high confidence (>85%)
  - Flags type promotions/demotions
  - Detects nested field movement

Example:
  ad_slot_position → slot_position  → similarity: 0.94 → "likely rename"
"""

from __future__ import annotations
import numpy as np
from loguru import logger
from typing import Any

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False
    logger.warning("sentence-transformers not installed — using character-level similarity")


# Type compatibility matrix (safe promotions vs breaking changes)
TYPE_PROMOTIONS = {
    ("int", "long"), ("int", "double"), ("float", "double"),
    ("long", "double"), ("int", "float"),
}
TYPE_DEMOTIONS = {
    ("double", "float"), ("long", "int"), ("double", "int"),
}


class SchemaEmbedder:
    """
    Semantic schema comparison using sentence embeddings.
    Falls back to character n-gram similarity if transformers unavailable.
    """

    MODEL_NAME = "all-MiniLM-L6-v2"    # Lightweight, fast, accurate

    def __init__(self):
        self._model = None
        if ST_AVAILABLE:
            try:
                self._model = SentenceTransformer(self.MODEL_NAME)
                logger.debug(f"SchemaEmbedder: loaded '{self.MODEL_NAME}'")
            except Exception as e:
                logger.warning(f"Could not load sentence transformer: {e}")

    def similarity(self, field_a: str, field_b: str) -> float:
        """
        Compute semantic similarity between two field names.

        Returns:
            Cosine similarity in [0, 1]
        """
        if self._model is not None:
            embs = self._model.encode([field_a, field_b], normalize_embeddings=True)
            return float(np.dot(embs[0], embs[1]))
        return self._char_ngram_similarity(field_a, field_b)

    def similarity_batch(self, field: str, candidates: list[str]) -> list[float]:
        """Compute similarity between one field and each candidate in a list."""
        return [self.similarity(field, c) for c in candidates]

    def batch_similarity(self, fields_a: list[str], fields_b: list[str]) -> np.ndarray:
        """
        Compute pairwise similarity matrix between two field lists.

        Returns:
            (len(a), len(b)) similarity matrix
        """
        if not fields_a or not fields_b:
            return np.zeros((len(fields_a), len(fields_b)))

        if self._model is not None:
            all_fields = fields_a + fields_b
            embs = self._model.encode(all_fields, normalize_embeddings=True)
            embs_a = embs[: len(fields_a)]
            embs_b = embs[len(fields_a):]
            return np.dot(embs_a, embs_b.T)

        # Fallback: character n-gram matrix
        return np.array([
            [self._char_ngram_similarity(a, b) for b in fields_b]
            for a in fields_a
        ])

    def find_best_match(
        self, field: str, candidates: list[str], threshold: float = 0.75
    ) -> dict[str, Any] | None:
        """
        Find the best semantic match for a field in a list of candidates.

        Returns:
            Dict with 'match' and 'similarity', or None if below threshold.
        """
        if not candidates:
            return None

        sims = [self.similarity(field, c) for c in candidates]
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]

        if best_sim >= threshold:
            return {"match": candidates[best_idx], "similarity": round(best_sim, 4)}
        return None

    def classify_type_change(self, old_type: str, new_type: str) -> str:
        """
        Classify a type change as 'safe_promotion', 'breaking_demotion', or 'breaking_change'.
        """
        old_t = old_type.lower().strip()
        new_t = new_type.lower().strip()
        if old_t == new_t:
            return "no_change"
        if (old_t, new_t) in TYPE_PROMOTIONS:
            return "safe_promotion"
        if (old_t, new_t) in TYPE_DEMOTIONS:
            return "breaking_demotion"
        return "breaking_change"

    # ── Fallback similarity ────────────────────────────────────────────────

    @staticmethod
    def _char_ngram_similarity(a: str, b: str, n: int = 3) -> float:
        """
        Character n-gram Jaccard similarity as fallback.
        Good enough for rename detection (slot_position vs ad_slot_position).
        """
        def ngrams(s: str, n: int) -> set:
            s = s.lower().replace("_", " ")
            return {s[i:i+n] for i in range(len(s) - n + 1)} if len(s) >= n else {s}

        set_a = ngrams(a, n)
        set_b = ngrams(b, n)
        if not set_a and not set_b:
            return 1.0
        intersection = len(set_a & set_b)
        union = len(set_a | set_b)
        return intersection / union if union > 0 else 0.0
