"""
Healer Agent — Self-healing executor for Cosmos/SCOPE pipelines.

Auto-applies fixes for:
  - Minor type mismatches (CAST)
  - Null injection (COALESCE)
  - Partition regeneration triggers
  - Join repartitioning hints
  - Schema alias mappings

Operates without engineer intervention for low-risk issues.
High-risk fixes are proposed but not auto-applied.
"""

from __future__ import annotations
from loguru import logger
from typing import Any

from aspis.healing.auto_fix import AutoFix
from aspis.healing.patch_generator import PatchGenerator


# Risk classification: which fix types are safe to auto-apply
AUTO_APPLY_SAFE = {"type_cast", "null_coalesce", "alias_mapping", "repartition_hint"}
PROPOSE_ONLY = {"schema_drop", "backfill_partition", "data_reload"}


class HealerAgent:
    """
    AI agent that applies self-healing fixes to Cosmos pipelines.
    Safe fixes are applied automatically; risky ones are proposed.
    """

    def __init__(self):
        self.auto_fix = AutoFix()
        self.patch_gen = PatchGenerator()

    def heal(self, findings: list[dict], telemetry: dict[str, Any]) -> dict[str, Any]:
        """
        Process all agent findings and apply/propose fixes.

        Args:
            findings: Aggregated findings from all agents
            telemetry: Full telemetry dict

        Returns:
            Dict with 'fixes' list (applied + proposed)
        """
        fixes = []

        for finding in findings:
            if finding["severity"] not in ("critical", "warning"):
                continue

            fix = self._route_fix(finding, telemetry)
            if fix:
                fixes.append(fix)

        logger.info(f"HealerAgent: generated {len(fixes)} fixes")
        return {"fixes": fixes}

    def _route_fix(self, finding: dict, telemetry: dict[str, Any]) -> dict | None:
        """Route a finding to the appropriate fix generator."""
        module = finding.get("module", "")
        message = finding.get("message", "")

        if "Skew" in module or "skew" in message.lower():
            return self._fix_skew(finding, telemetry)

        if "Schema" in module or "rename" in message.lower() or "Type change" in message:
            return self._fix_schema(finding, telemetry)

        if "Drift" in module or "null rate" in message.lower():
            return self._fix_null_rate(finding, telemetry)

        if "Cost" in module or "runtime" in message.lower():
            return self._fix_cost(finding, telemetry)

        return None

    def _fix_skew(self, finding: dict, telemetry: dict[str, Any]) -> dict:
        patch = self.patch_gen.generate_repartition_patch(
            join_columns=self._extract_columns(finding["message"]),
            parallelism=400,
        )
        return {
            "title": "Auto-Repartition: Join Skew Fix",
            "patch": patch,
            "fix_type": "repartition_hint",
            "auto_applied": True,
            "severity": finding["severity"],
        }

    def _fix_schema(self, finding: dict, telemetry: dict[str, Any]) -> dict:
        schema_changes = []
        for change in telemetry.get("schema_changes", []):
            if change.get("fix"):
                schema_changes.append(change["fix"])

        patch = self.patch_gen.generate_schema_fix(
            changes=telemetry.get("schema", {}),
            prev_schema=telemetry.get("prev_schema", {}),
        )
        return {
            "title": "Schema Auto-Fix: Alias + Cast Mapping",
            "patch": patch,
            "fix_type": "alias_mapping",
            "auto_applied": "rename" in finding["message"].lower(),
            "severity": finding["severity"],
        }

    def _fix_null_rate(self, finding: dict, telemetry: dict[str, Any]) -> dict:
        cols = self._extract_columns(finding["message"])
        patch = self.patch_gen.generate_null_coalesce_patch(columns=cols)
        return {
            "title": "Null Safety: COALESCE Fix",
            "patch": patch,
            "fix_type": "null_coalesce",
            "auto_applied": True,
            "severity": finding["severity"],
        }

    def _fix_cost(self, finding: dict, telemetry: dict[str, Any]) -> dict:
        patch = self.patch_gen.generate_cost_optimization_patch()
        return {
            "title": "Cost Optimization: Parallelism + Partition Tuning",
            "patch": patch,
            "fix_type": "repartition_hint",
            "auto_applied": False,  # Propose only
            "severity": finding["severity"],
        }

    @staticmethod
    def _extract_columns(message: str) -> list[str]:
        """Extract quoted column names from a message string."""
        import re
        return re.findall(r"'(\w+)'", message) or ["auction_id_64"]
