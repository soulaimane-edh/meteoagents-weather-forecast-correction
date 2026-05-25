from __future__ import annotations

from tools.data_quality_tool import load_and_validate_forecast
from tools.logging_tool import write_json_log


class DataQualityAgent:
    name = "data_quality_agent"

    def run(self, input_path):
        write_json_log(self.name, "start", "running", {"input_path": str(input_path)})
        df, report = load_and_validate_forecast(input_path)
        write_json_log(self.name, "finish", "success" if report.get("valid") else "failure", report)
        return df, report
