from __future__ import annotations

from tools.logging_tool import write_json_log
from tools.quantile_tool import create_quantile_forecast


class QuantileReportAgent:
    name = "quantile_report_agent"

    def run(self, corrected_df, forecast_date=None):
        write_json_log(self.name, "start", "running", {"rows": len(corrected_df)})
        df, report = create_quantile_forecast(corrected_df, forecast_date=forecast_date)
        write_json_log(self.name, "finish", "success" if report.get("valid") else "failure", report)
        return df, report
