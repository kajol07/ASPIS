"""
LLM Optimizer — Uses OpenAI GPT-4o to rewrite and optimize SCOPE queries.

Given:
  - Logical plan snippet
  - Schema
  - Agent findings (skew, cost, drift)

Produces:
  - Optimized SCOPE query with inline comments explaining each change
  - Estimated improvement rationale

Falls back gracefully if OpenAI API is unavailable.
"""

from __future__ import annotations
import os
from loguru import logger
from typing import Any


SYSTEM_PROMPT = """You are an expert in Microsoft Cosmos / SCOPE query optimization.
You receive a SCOPE logical plan, its schema, and a list of performance findings.
Your job is to rewrite the SCOPE script to fix all issues found, optimizing for:
1. Eliminating join skew (use DISTRIBUTEBY, BROADCASTJOIN hints)
2. Reducing shuffle (use partition pruning, early filters)
3. Handling schema changes safely (CAST, COALESCE, aliases)
4. Reducing cost (parallelism tuning, SAMPLESIZE hints)

Output ONLY the improved SCOPE script with inline comments starting with // ASPIS:.
Do not add explanation outside the code block."""

USER_TEMPLATE = """
SCOPE Logical Plan:
{logical_plan}

Schema (field: type):
{schema_str}

Issues Found:
{findings_str}

Rewrite the SCOPE script to fix all issues above.
"""


class LLMOptimizer:
    """
    LLM-based SCOPE code optimizer using OpenAI GPT-4o.
    Generates optimized rewrites with inline explanations.
    """

    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY", "")
        self.model = os.getenv("LLM_MODEL", "gpt-4o")
        self._client = None

    def optimize(
        self,
        logical_plan: str,
        schema: dict[str, str],
        findings: list[dict],
    ) -> str | None:
        """
        Call LLM to rewrite the SCOPE query based on agent findings.

        Args:
            logical_plan: SCOPE query / logical plan string
            schema: Current schema dict (field -> type)
            findings: List of findings from all agents

        Returns:
            Optimized SCOPE code string, or None if unavailable
        """
        if not self.api_key or self.api_key == "your_openai_api_key_here":
            logger.info("LLM Optimizer: No API key configured — using rule-based fallback")
            return self._rule_based_fallback(logical_plan, findings)

        try:
            client = self._get_client()
            schema_str = "\n".join(f"  {k}: {v}" for k, v in schema.items())
            findings_str = "\n".join(
                f"- [{f['severity'].upper()}] {f['module']}: {f['message']}"
                for f in findings
            )
            user_msg = USER_TEMPLATE.format(
                logical_plan=logical_plan,
                schema_str=schema_str,
                findings_str=findings_str,
            )

            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.1,
                max_tokens=1500,
            )

            result = response.choices[0].message.content.strip()
            logger.success(f"LLM Optimizer: Generated {len(result)} char optimized query")
            return result

        except Exception as e:
            logger.warning(f"LLM Optimizer API call failed: {e}. Using fallback.")
            return self._rule_based_fallback(logical_plan, findings)

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key)
        return self._client

    @staticmethod
    def _rule_based_fallback(logical_plan: str, findings: list[dict]) -> str:
        """
        Rule-based fallback optimizer when LLM is not available.
        Applies deterministic SCOPE optimization patterns.
        """
        plan = logical_plan or _DEFAULT_SCOPE_PLAN

        has_skew = any("skew" in f["message"].lower() or "Skew" in f["module"] for f in findings)
        has_cost = any("Cost" in f["module"] for f in findings)
        has_schema = any("Schema" in f["module"] for f in findings)

        patches = []

        if has_skew:
            patches.append(
                "// ASPIS: High join skew detected on auction_id_64\n"
                "// ASPIS: Added DISTRIBUTEBY 400 buckets to balance vertex load\n"
                "@fact_distributed = SELECT *\n"
                "    FROM FactImpressions\n"
                "    DISTRIBUTEBY auction_id_64 INTO 400 BUCKETS;\n\n"
                "// ASPIS: Use broadcast join for small dimension table\n"
                "@campaign_broadcast = SELECT campaign_id, campaign_type, budget_usd\n"
                "    FROM CampaignDimension\n"
                "    BROADCASTJOIN;\n\n"
                "@result = SELECT\n"
                "    f.auction_id_64,\n"
                "    f.impression_count,\n"
                "    f.revenue_usd,\n"
                "    c.campaign_type\n"
                "    FROM @fact_distributed AS f\n"
                "    JOIN @campaign_broadcast AS c ON f.campaign_id == c.campaign_id;"
            )

        if has_cost:
            patches.append(
                "// ASPIS: Cost optimization — increase parallelism\n"
                "SET @@ReduceParallelism = 400;\n"
                "SET @@JoinParallelism = 400;\n"
                "// ASPIS: Push down filters early to reduce input size\n"
                "// Move WHERE clauses before JOIN operations"
            )

        if has_schema:
            patches.append(
                "// ASPIS: Schema fix — safe alias + cast\n"
                "@schema_fixed = SELECT\n"
                "    *,\n"
                "    (ad_slot_position ?? slot_position) AS slot_position,\n"
                "    COALESCE(revenue_usd, 0.0) AS revenue_usd\n"
                "    FROM InputTable;"
            )

        if not patches:
            patches.append(
                "// ASPIS: No critical issues found — query looks optimal.\n"
                + plan
            )

        return "\n\n".join(patches)


_DEFAULT_SCOPE_PLAN = """\
// Original SCOPE query (before ASPIS optimization)
@result = SELECT
    f.auction_id_64,
    f.impression_count,
    f.revenue_usd,
    c.campaign_type
    FROM FactImpressions AS f
    JOIN CampaignDimension AS c ON f.campaign_id == c.campaign_id;

OUTPUT @result TO @output_path
    USING DefaultTextOutputter(delimiter: ',');"""
