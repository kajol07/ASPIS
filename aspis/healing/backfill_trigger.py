"""
Backfill Trigger — Plans and executes Cosmos partition backfill jobs
when ASPIS detects missing or corrupted partitions.
"""

from __future__ import annotations
from datetime import datetime, timedelta
from loguru import logger
from typing import Any


class BackfillTrigger:
    """
    Plans backfill operations for missing Cosmos partitions.
    In production: submits SCOPE jobs via the Cosmos REST API.
    In demo: returns a backfill plan (dry-run).
    """

    def plan(self, telemetry: dict[str, Any], lookback_days: int = 3) -> str:
        """
        Generate a backfill plan for missing partitions.

        Args:
            telemetry: Job telemetry dict
            lookback_days: How many days back to check for gaps

        Returns:
            SCOPE backfill script snippet as string
        """
        job_name = telemetry.get("job_name", "UnknownJob")
        date = telemetry.get("date", datetime.utcnow().strftime("%Y-%m-%d"))
        vc = telemetry.get("metadata", {}).get("vc", "cosmos09/cosmosadmin")

        missing_dates = self._detect_missing_partitions(telemetry, lookback_days)

        if not missing_dates:
            return f"// No missing partitions detected for {job_name} @ {date}"

        date_list = ", ".join(f'"{d}"' for d in missing_dates)
        logger.warning(f"BackfillTrigger: {len(missing_dates)} missing partitions for {job_name}")

        return f"""\
// ============================================================
// ASPIS Backfill Trigger — {job_name}
// Missing partitions: {missing_dates}
// Target VC: {vc}
// ============================================================

#DECLARE backfill_dates string[] = new string[] {{ {date_list} }};
#DECLARE job_name string = "{job_name}";

// Backfill loop — regenerate each missing partition
FOREACH @partition_date IN @backfill_dates
DO
    #DECLARE input_path string = @"adl://cosmos09.azuredatalakestore.net/data/"
                                + @partition_date + "/input.ss";
    #DECLARE output_path string = @"adl://cosmos09.azuredatalakestore.net/data/"
                                + @partition_date + "/output.ss";

    @backfill_data =
        EXTRACT *
        FROM @input_path
        USING Extractors.SStream();

    // Apply same transformation logic as main pipeline
    @processed =
        SELECT *,
               impression_count * revenue_usd AS weighted_revenue
        FROM @backfill_data
        WHERE quick_back_rate < 0.8;

    OUTPUT @processed
        TO @output_path
        USING Outputters.SStream(compress: true);

    // Log backfill completion
    @audit =
        SELECT "{job_name}" AS job_name,
               @partition_date AS partition_date,
               COUNT(*) AS rows_backfilled,
               DateTime.UtcNow AS completed_at
        FROM @processed;

    OUTPUT @audit
        TO @"adl://cosmos09.azuredatalakestore.net/audit/backfill_log.ss"
        USING Outputters.SStream();
END FOREACH;
// ============================================================
// Submit via: scope submit -i backfill_{job_name}.script
//             -vc {vc} -tokens 800
// ============================================================
"""

    def _detect_missing_partitions(
        self, telemetry: dict[str, Any], lookback_days: int
    ) -> list[str]:
        """
        Check for missing dates in metrics time series.

        Returns:
            List of missing date strings (YYYY-MM-DD)
        """
        metrics = telemetry.get("metrics", [])
        dates_with_data = {m.get("date") for m in metrics if m.get("date")}

        end_date = datetime.strptime(
            telemetry.get("date", datetime.utcnow().strftime("%Y-%m-%d")), "%Y-%m-%d"
        )
        missing = []
        for i in range(lookback_days, 0, -1):
            check_date = (end_date - timedelta(days=i)).strftime("%Y-%m-%d")
            if check_date not in dates_with_data:
                missing.append(check_date)

        return missing
