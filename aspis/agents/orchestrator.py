"""
ASPIS Orchestrator — Central AI Agent that coordinates all sub-agents.

Flow:
  1. Receive telemetry (metrics + schema + logical plan)
  2. Fan out to all specialist agents in parallel
  3. Aggregate findings
  4. Generate prioritized action plan
  5. Trigger healer for auto-fixable issues
  6. Return unified report
"""

from __future__ import annotations
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from loguru import logger
from typing import Any

from aspis.agents.skew_agent import SkewAgent
from aspis.agents.schema_agent import SchemaAgent
from aspis.agents.drift_agent import DriftAgent
from aspis.agents.cost_agent import CostAgent
from aspis.agents.healer_agent import HealerAgent
from aspis.agents.llm_optimizer import LLMOptimizer


class ASPISOrchestrator:
    """
    Central orchestrator that fans out to all specialist AI agents,
    aggregates findings, and drives the self-healing loop.
    """

    def __init__(self):
        self.skew_agent = SkewAgent()
        self.schema_agent = SchemaAgent()
        self.drift_agent = DriftAgent()
        self.cost_agent = CostAgent()
        self.healer = HealerAgent()
        self.llm_optimizer = LLMOptimizer()

    def analyze(self, telemetry: dict[str, Any]) -> dict[str, Any]:
        """
        Run full ASPIS analysis on Cosmos job telemetry.

        Args:
            telemetry: Dict with keys:
                - 'metrics': list of job metric dicts
                - 'schema': dict of field_name -> dtype (current)
                - 'prev_schema': dict of field_name -> dtype (previous, optional)
                - 'logical_plan': str SCOPE logical plan snippet

        Returns:
            Unified report dict with findings, cost_analysis, and auto_fixes
        """
        start = time.perf_counter()
        logger.info("🛡️  ASPIS Orchestrator — starting analysis pipeline")

        findings: list[dict] = []
        agent_results: dict[str, Any] = {}

        # ── Fan out to all agents in parallel ──────────────────────────────
        agents = {
            "skew": lambda: self.skew_agent.analyze(telemetry),
            "schema": lambda: self.schema_agent.analyze(telemetry),
            "drift": lambda: self.drift_agent.analyze(telemetry),
            "cost": lambda: self.cost_agent.analyze(telemetry),
        }

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(fn): name for name, fn in agents.items()}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    result = future.result()
                    agent_results[name] = result
                    findings.extend(result.get("findings", []))
                    logger.success(f"  ✅ {name.capitalize()} Agent — {len(result.get('findings', []))} findings")
                except Exception as exc:
                    logger.error(f"  ❌ {name.capitalize()} Agent failed: {exc}")
                    findings.append({
                        "module": name.capitalize() + " Agent",
                        "severity": "warning",
                        "message": f"Agent error: {exc}",
                        "impact": "Unknown",
                    })

        # ── Cost analysis summary ───────────────────────────────────────────
        cost_analysis = agent_results.get("cost", {}).get("cost_analysis", {})

        # ── Self-healing: apply auto-fixes ─────────────────────────────────
        heal_result = self.healer.heal(findings, telemetry)
        auto_fixes = heal_result.get("fixes", [])

        # ── LLM code optimization (if skew or cost issues found) ───────────
        critical_findings = [f for f in findings if f["severity"] in ("critical", "warning")]
        llm_patch = None
        if critical_findings and telemetry.get("logical_plan"):
            try:
                llm_patch = self.llm_optimizer.optimize(
                    logical_plan=telemetry["logical_plan"],
                    schema=telemetry.get("schema", {}),
                    findings=critical_findings,
                )
                if llm_patch:
                    auto_fixes.append({
                        "title": "LLM-Optimized SCOPE Query",
                        "patch": llm_patch,
                        "source": "llm",
                    })
            except Exception as e:
                logger.warning(f"LLM optimizer skipped: {e}")

        # ── Sort findings by severity ───────────────────────────────────────
        severity_order = {"critical": 0, "warning": 1, "info": 2, "ok": 3}
        findings.sort(key=lambda f: severity_order.get(f["severity"], 99))

        elapsed = time.perf_counter() - start
        logger.info(f"🛡️  ASPIS analysis complete in {elapsed:.2f}s — "
                    f"{len(findings)} findings, {len(auto_fixes)} fixes")

        return {
            "findings": findings,
            "cost_analysis": cost_analysis,
            "auto_fixes": auto_fixes,
            "elapsed_seconds": round(elapsed, 3),
        }
