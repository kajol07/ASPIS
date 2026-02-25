"""
AutoFix — Lightweight auto-fix applicator used by HealerAgent.
Tracks which fixes were applied and logs outcomes.
"""

from __future__ import annotations
from loguru import logger


class AutoFix:
    """
    Tracks and logs auto-applied fixes.
    In production: would push patches to a SCOPE script revision system.
    """

    def __init__(self):
        self._applied: list[dict] = []

    def apply(self, fix_type: str, patch: str, context: dict | None = None) -> bool:
        """
        Record an auto-applied fix.

        Args:
            fix_type: Type of fix (e.g., 'type_cast', 'null_coalesce')
            patch: SCOPE code patch string
            context: Optional metadata dict

        Returns:
            True if applied successfully
        """
        record = {
            "fix_type": fix_type,
            "patch_length": len(patch),
            "context": context or {},
        }
        self._applied.append(record)
        logger.info(f"AutoFix applied: {fix_type} ({len(patch)} chars)")
        return True

    def get_applied(self) -> list[dict]:
        """Return all applied fixes in this session."""
        return list(self._applied)

    def count(self) -> int:
        return len(self._applied)

    def reset(self) -> None:
        self._applied.clear()
