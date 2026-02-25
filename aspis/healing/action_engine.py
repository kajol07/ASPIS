"""
Action Engine — Dispatches auto-healing actions based on ASPIS findings.

For each finding severity + type, maps to a concrete action:
  - Skew (critical)     → SCOPE repartition patch
  - Schema rename       → Column alias mapping patch
  - Type demotion       → SCOPE CAST fix
  - Null injection      → Null-handling WHERE clause patch
  - Missing partition   → Backfill trigger
  - Cost overrun        → AU limit adjustment suggestion
"""

from __future__ import annotations
from loguru import logger
from typing import Any

from aspis.healing.patch_generator import ScopePatchGenerator
from aspis.healing.backfill_trigger import BackfillTrigger


class ActionEngine:
    """
    Central self-healing dispatcher. Maps ASPIS findings to concrete fixes.
    Applies auto-fixable issues; surfaces non-auto-fixes as patch proposals.
    """

    # Actions that can be applied automatically (no human review required)
    AUTO_APPLY_ACTIONS = {"cast_fix", "null_handling", "column_alias"}

    def __init__(self):
        self.patch_gen = ScopePatchGenerator()
        self.backfill = BackfillTrigger()

    def dispatch(self, findings: list[dict], telemetry: dict[str, Any]) -> dict[str, Any]:
        """
        Process all findings and produce actionable fixes.

        Args:
            findings: List of finding dicts from all agents
            telemetry: Full telemetry dict

        Returns:
            Dict with 'fixes' (patches), 'auto_applied' (count), 'escalations'
        """
        fixes = []
        auto_applied = 0
        escalations = []

        for finding in findings:
            if finding["severity"] == "ok":
                continue

            module = finding.get("module", "")
            message = finding.get("message", "")

            # ── Skew: generate repartition SCOPE patch ─────────────────
            if "Skew" in module and finding["severity"] in ("critical", "warning"):
                col = self._extract_column(message)
                patch = self.patch_gen.repartition_patch(col)
                fixes.append({
                    "title": f"Auto-Fix: Repartition on '{col}' to resolve skew",
                    "patch": patch,
                    "action_type": "repartition",
                    "auto_applied": False,
                    "severity": finding["severity"],
                })

            # ── Schema rename: generate column alias mapping ────────────
            elif "Schema" in module and "rename" in message.lower():
                patch = self.patch_gen.column_alias_patch(message)
                fixes.append({
                    "title": "Auto-Fix: Column alias mapping for renamed field",
                    "patch": patch,
                    "action_type": "column_alias",
                    "auto_applied": True,
                    "severity": finding["severity"],
                })
                auto_applied += 1

            # ── Schema type demotion: generate CAST fix ─────────────────
            elif "Schema" in module and ("demotion" in message.lower() or "type" in message.lower()):
                patch = self.patch_gen.cast_fix_patch(message)
                fixes.append({
                    "title": "Auto-Fix: SCOPE CAST to handle type change",
                    "patch": patch,
                    "action_type": "cast_fix",
                    "auto_applied": True,
                    "severity": finding["severity"],
                })
                auto_applied += 1

            # ── Null injection: add null guard ──────────────────────────
            elif "null" in message.lower() and finding["severity"] in ("critical", "warning"):
                col = self._extract_column(message) or "affected_column"
                patch = self.patch_gen.null_guard_patch(col)
                fixes.append({
                    "title": f"Auto-Fix: Null handling for '{col}'",
                    "patch": patch,
                    "action_type": "null_handling",
                    "auto_applied": True,
                    "severity": finding["severity"],
                })
                auto_applied += 1

            # ── Missing partition: trigger backfill ─────────────────────
            elif "partition" in message.lower() or "missing" in message.lower():
                backfill_plan = self.backfill.plan(telemetry)
                fixes.append({
                    "title": "Backfill Trigger: Re-generate missing partition",
                    "patch": backfill_plan,
                    "action_type": "backfill",
                    "auto_applied": False,
                    "severity": finding["severity"],
                })
                escalations.append(finding)

            # ── Critical findings with no auto-fix ─────────────────────
            elif finding["severity"] == "critical":
                escalations.append(finding)

        logger.info(
            f"ActionEngine: {len(fixes)} fixes generated, "
            f"{auto_applied} auto-applied, {len(escalations)} escalations"
        )

        return {
            "fixes": fixes,
            "auto_applied": auto_applied,
            "escalations": escalations,
        }

    @staticmethod
    def _extract_column(message: str) -> str:
        """Extract column name from a finding message (heuristic)."""
        import re
        # Match patterns like: on 'auction_id_64' or for 'slot_position'
        match = re.search(r"['\"](\w+)['\"]", message)
        return match.group(1) if match else "unknown_column"
