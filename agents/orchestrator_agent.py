from __future__ import annotations

from pathlib import Path
from typing import Any

from agents.data_quality_agent import DataQualityAgent
from agents.forecast_correction_agent import ForecastCorrectionAgent
from agents.quantile_report_agent import QuantileReportAgent
from tools.export_tool import export_dataframe
from tools.llm_tool import generate_llm_summary
from tools.logging_tool import write_json_log


class OrchestratorAgent:
    name = "orchestrator_agent"

    def __init__(self):
        self.data_quality_agent = DataQualityAgent()
        self.forecast_correction_agent = ForecastCorrectionAgent()
        self.quantile_report_agent = QuantileReportAgent()

    def run(self, input_path: str | Path, output_path: str | Path, require_approval: bool = True, auto_approve: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {
            "valid": False,
            "saved": False,
            "output_path": None,
            "reports": {},
        }
        write_json_log(self.name, "start_workflow", "running", {"input_path": str(input_path), "output_path": str(output_path)})

        cleaned_df, dq_report = self.data_quality_agent.run(input_path)
        result["reports"]["data_quality"] = dq_report
        if not dq_report.get("valid"):
            write_json_log(self.name, "stop", "failure", {"reason": "data_quality_failed"})
            return result

        corrected_df, model_report = self.forecast_correction_agent.run(cleaned_df)
        result["reports"]["model_inference"] = model_report
        if not model_report.get("valid"):
            write_json_log(self.name, "stop", "failure", {"reason": "model_inference_failed"})
            return result

        quantile_df, quantile_report = self.quantile_report_agent.run(corrected_df)
        result["reports"]["quantiles"] = quantile_report
        if not quantile_report.get("valid"):
            write_json_log(self.name, "stop", "failure", {"reason": "quantile_failed"})
            return result

        summary = generate_llm_summary(result["reports"])
        result["reports"]["llm_or_fallback_summary"] = summary
        print("\n=== HUMAN CHECKPOINT ===")
        print("Data quality warnings:", dq_report.get("warnings", []))
        print("Model inference report:", model_report)
        print("\nFirst corrected rows:")
        print(corrected_df[["valid_time", "leadtime_hours", "member", "t2m", "predicted_residual", "t2m_corrected"]].head())
        print("\nFirst quantile rows:")
        print(quantile_df.head())
        print("\nSummary:")
        print(summary)

        approved = auto_approve
        if require_approval and not auto_approve:
            try:
                answer = input("Approve export? yes/no ").strip().lower()
                approved = answer in {"yes", "y"}
            except EOFError:
                print("No approval input received. Export skipped.")
                approved = False
        if not approved:
            result["valid"] = False
            write_json_log(self.name, "human_approval", "rejected", {})
            return result

        saved_path, export_report = export_dataframe(quantile_df, output_path)
        result["reports"]["export"] = export_report
        if not export_report.get("valid"):
            write_json_log(self.name, "export", "failure", export_report)
            return result
        result["valid"] = True
        result["saved"] = True
        result["output_path"] = str(saved_path)
        write_json_log(self.name, "finish_workflow", "success", result)
        return result
