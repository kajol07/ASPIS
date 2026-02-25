"""
Schema Agent — Detects schema evolution using sentence embeddings.

Instead of simple field name diff:
  - Computes semantic similarity between field names
  - Detects: renames, type changes, nested field movement, dropped fields
  - Generates auto-mapping + SCOPE CAST fixes

Example:
  Yesterday: ad_slot_position (int)
  Today:     slot_position (int)
  AI:        "95% semantic similarity — likely rename. Apply alias mapping."
"""

from __future__ import annotations
from loguru import logger
from typing import Any

from aspis.models.schema_embedder import SchemaEmbedder


# Similarity thresholds
RENAME_THRESHOLD = 0.85       # high similarity → likely rename
RELATED_THRESHOLD = 0.65      # medium similarity → possibly related


class SchemaAgent:
    """
    AI agent that detects schema drift in Cosmos SCOPE pipeline inputs/outputs
    using semantic embeddings for intelligent rename and type-change detection.
    """

    def __init__(self):
        self.embedder = SchemaEmbedder()

    def analyze(self, telemetry: dict[str, Any]) -> dict[str, Any]:
        """
        Compare current schema against previous schema snapshot.

        Args:
            telemetry: Telemetry dict with:
                - 'schema': current schema (field_name -> dtype)
                - 'prev_schema': previous schema (field_name -> dtype)

        Returns:
            Dict with 'findings' and 'schema_changes'
        """
        current = telemetry.get("schema", {})
        previous = telemetry.get("prev_schema", {})

        if not previous:
            return {
                "findings": [{
                    "module": "Schema Agent",
                    "severity": "info",
                    "message": "No previous schema snapshot available. Baseline captured.",
                    "impact": "—",
                }],
                "schema_changes": [],
            }

        findings = []
        changes = []

        current_fields = set(current.keys())
        previous_fields = set(previous.keys())

        # ── 1. Exact field drops ──────────────────────────────────────────
        dropped = previous_fields - current_fields
        added = current_fields - previous_fields

        for field in dropped:
            # Check if semantically similar to a new field → likely rename
            rename_match = self._find_semantic_match(field, list(added), threshold=RENAME_THRESHOLD)
            if rename_match:
                similarity = rename_match["similarity"]
                new_field = rename_match["match"]
                type_changed = previous.get(field) != current.get(new_field)
                msg = (
                    f"'{field}' → '{new_field}' "
                    f"({similarity:.0%} semantic similarity — likely rename"
                    + (f", type changed: {previous[field]}→{current[new_field]}" if type_changed else "")
                    + ")"
                )
                changes.append({
                    "change_type": "rename" + ("+type_change" if type_changed else ""),
                    "old_field": field,
                    "new_field": new_field,
                    "similarity": similarity,
                    "fix": self._generate_alias_fix(field, new_field, previous.get(field), current.get(new_field)),
                })
                findings.append({
                    "module": "Schema Agent",
                    "severity": "warning" if type_changed else "info",
                    "message": msg,
                    "impact": "Pipeline may fail without alias mapping",
                })
                added.discard(new_field)  # consumed
            else:
                changes.append({"change_type": "dropped", "field": field})
                findings.append({
                    "module": "Schema Agent",
                    "severity": "critical",
                    "message": f"Field '{field}' dropped with no semantic match. Pipeline will break.",
                    "impact": "Pipeline crash / silent null",
                })

        # ── 2. Purely new fields ──────────────────────────────────────────
        for field in added:
            changes.append({"change_type": "added", "field": field, "dtype": current.get(field)})
            findings.append({
                "module": "Schema Agent",
                "severity": "info",
                "message": f"New field added: '{field}' ({current.get(field, 'unknown')})",
                "impact": "—",
            })

        # ── 3. Type changes for common fields ────────────────────────────
        common = previous_fields & current_fields
        for field in common:
            prev_type = previous.get(field)
            curr_type = current.get(field)
            if prev_type != curr_type:
                changes.append({
                    "change_type": "type_change",
                    "field": field,
                    "old_type": prev_type,
                    "new_type": curr_type,
                    "fix": self._generate_cast_fix(field, prev_type, curr_type),
                })
                findings.append({
                    "module": "Schema Agent",
                    "severity": "warning",
                    "message": f"Type change on '{field}': {prev_type} → {curr_type}. Auto-cast available.",
                    "impact": "Implicit cast or overflow risk",
                })

        if not findings:
            findings.append({
                "module": "Schema Agent",
                "severity": "ok",
                "message": f"Schema stable. {len(common)} fields unchanged.",
                "impact": "—",
            })

        logger.debug(f"SchemaAgent: {len(changes)} changes detected")
        return {"findings": findings, "schema_changes": changes}

    def _find_semantic_match(
        self, field: str, candidates: list[str], threshold: float = RENAME_THRESHOLD
    ) -> dict | None:
        """Find the best semantic match for a field among candidates."""
        if not candidates:
            return None
        scores = self.embedder.similarity_batch(field, candidates)
        if not scores:
            return None
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        best_score = scores[best_idx]
        if best_score >= threshold:
            return {"match": candidates[best_idx], "similarity": best_score}
        return None

    @staticmethod
    def _generate_alias_fix(old: str, new: str, old_type: str | None, new_type: str | None) -> str:
        """Generate SCOPE alias mapping fix."""
        cast_str = f"(CAST {old} AS {new_type})" if old_type != new_type and new_type else old
        return (
            f"// ASPIS Auto-Fix: Field rename mapping\n"
            f"@fixed = SELECT *,\n"
            f"    {cast_str} AS {new}\n"
            f"    FROM InputTable\n"
            f"    WHERE {new} IS NULL;  // backfill renamed column"
        )

    @staticmethod
    def _generate_cast_fix(field: str, old_type: str | None, new_type: str | None) -> str:
        """Generate SCOPE CAST fix for type changes."""
        return (
            f"// ASPIS Auto-Fix: Safe type cast\n"
            f"@fixed = SELECT *,\n"
            f"    (CAST {field} AS {new_type ?? 'string'}) AS {field}\n"
            f"    FROM InputTable;"
        )
