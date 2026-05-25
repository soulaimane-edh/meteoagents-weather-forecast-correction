from __future__ import annotations

from tools.logging_tool import write_json_log
from tools.model_inference_tool import run_model_inference


class ForecastCorrectionAgent:
    name = "forecast_correction_agent"

    def run(self, cleaned_df):
        write_json_log(self.name, "start", "running", {"rows": len(cleaned_df)})
        df, report = run_model_inference(cleaned_df)
        write_json_log(self.name, "finish", "success" if report.get("valid") else "failure", report)
        return df, report
