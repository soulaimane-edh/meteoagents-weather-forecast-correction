from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from tools.data_quality_tool import load_and_validate_forecast
from tools.export_tool import export_dataframe
from tools.logging_tool import log_action, write_json_log
from tools.model_inference_tool import run_model_inference
from tools.quantile_tool import create_quantile_forecast

PIPELINE_VERSION = "real_pipeline_temperature_safe_v3"

app = FastAPI(
    title="MeteoAgents Real Pipeline API",
    version="2.0.0",
    description="FastAPI backend connected to the real MeteoAgents NWP CSV -> PyTorch correction -> quantile forecast workflow.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

approval_state: dict[str, Any] = {
    "approved": False,
    "approved_by": None,
    "approved_at": None,
    "forecast_id": None,
}

latest_state: dict[str, Any] = {
    "input_path": None,
    "uploaded_filename": None,
    "forecast_date": None,
    "forecast_id": None,
    "reports": {},
    "cleaned_preview": [],
    "corrected_preview": [],
    "quantiles": [],
    "export_path": None,
}

latest_quantile_df: pd.DataFrame | None = None


class ApprovalRequest(BaseModel):
    reviewer: str = "Human reviewer"


class ResetApprovalRequest(BaseModel):
    forecast_id: str | None = None


class ExportRequest(BaseModel):
    output_path: str = "data/output/react_real_pipeline_forecast.csv"


def _project_root() -> Path:
    return Path(__file__).resolve().parent


def _default_input_path() -> Path:
    return _project_root() / "data" / "input" / "Forecast_20260501_0000.csv"


def _now_label() -> str:
    return datetime.now().strftime("%d/%m/%Y %H:%M:%S")


def _safe_records(df: pd.DataFrame, limit: int | None = None) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    work = df.copy()
    if limit is not None:
        work = work.head(limit).copy()
    for col in work.columns:
        if pd.api.types.is_datetime64_any_dtype(work[col]):
            work[col] = work[col].dt.strftime("%Y-%m-%d %H:%M:%S")
    work = work.replace({float("inf"): None, float("-inf"): None})
    work = work.where(pd.notna(work), None)
    return work.to_dict(orient="records")


def _make_forecast_id(report: dict[str, Any]) -> str:
    model_time = report.get("model_time") or datetime.now(timezone.utc).isoformat()
    return "real_forecast_" + str(model_time).replace(":", "").replace("-", "").replace("T", "_").split(".")[0]


def artifact_status() -> dict[str, Any]:
    required = [
        "models/pytorch_weather_mlp_model.pth",
        "models/weather_feature_columns.pkl",
        "models/weather_imputer.pkl",
        "models/weather_scaler.pkl",
        "models/weather_model_metadata.pkl",
    ]
    root = _project_root()
    files = []
    ok = True
    for rel in required:
        path = root / rel
        exists = path.exists()
        size = path.stat().st_size if exists else 0
        if not exists or size == 0:
            ok = False
        files.append({"name": Path(rel).name, "exists": exists, "size_bytes": size})
    return {"healthy": ok, "files": files}


def _alerts_from_reports(reports: dict[str, Any], approval: dict[str, Any], export_path: str | None) -> list[dict[str, str]]:
    alerts: list[dict[str, str]] = []
    for name, report in reports.items():
        for error in report.get("errors", []) or []:
            alerts.append({"level": "critical", "title": f"{name} error", "text": str(error)})
        for warning in report.get("warnings", []) or []:
            alerts.append({"level": "warning", "title": f"{name} warning", "text": str(warning)})
    dq_missing = reports.get("data_quality", {}).get("missing_values", {}) or {}
    if "cin" in dq_missing:
        alerts.append({"level": "warning", "title": "CIN missing values", "text": f"cin has {dq_missing['cin']} missing values. This is reported but not fatal."})
    if reports.get("model_inference", {}).get("valid"):
        alerts.append({"level": "success", "title": "PyTorch model inference succeeded", "text": "Real trained model generated non-zero residual corrections."})
    if reports.get("quantile", {}).get("valid"):
        alerts.append({"level": "success", "title": "Quantiles generated", "text": "Final probabilistic forecast has 28 horizons from 6h to 168h."})
    if approval.get("approved"):
        alerts.append({"level": "success", "title": "Human approval completed", "text": f"Approved by {approval.get('approved_by')} at {approval.get('approved_at')}."})
    else:
        alerts.append({"level": "warning", "title": "Human approval pending", "text": "Export requires approval before final CSV is saved."})
    if export_path:
        alerts.append({"level": "success", "title": "CSV exported", "text": export_path})
    return alerts



def _clear_runtime_results() -> None:
    """Clear previous runtime results so the frontend never shows stale bad tables."""
    latest_state.update(
        {
            "forecast_date": None,
            "forecast_id": None,
            "reports": {},
            "cleaned_preview": [],
            "corrected_preview": [],
            "quantiles": [],
            "export_path": None,
        }
    )
    global latest_quantile_df
    latest_quantile_df = None
    approval_state.update({"approved": False, "approved_by": None, "approved_at": None, "forecast_id": None})


def _validate_quantile_values_for_api(quantile_df: pd.DataFrame) -> None:
    """Refuse impossible temperature values before returning anything to the frontend."""
    if quantile_df is None or quantile_df.empty:
        raise HTTPException(status_code=422, detail="Quantile table is empty.")
    quantile_cols = ["q0.025", "q0.25", "q0.5", "q0.75", "q0.975"]
    missing = [c for c in quantile_cols if c not in quantile_df.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"Quantile table missing columns: {missing}")
    values = quantile_df[quantile_cols].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any():
        raise HTTPException(status_code=422, detail="Quantile table contains NaN values.")
    q_min = float(values.min().min())
    q_max = float(values.max().max())
    if q_min < -80 or q_max > 60:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Impossible Celsius quantiles detected before API response: min={q_min}, max={q_max}. "
                "The backend refused to return stale or corrupted forecast values. Restart the fixed backend and rerun the pipeline."
            ),
        )

def _analysis_from_quantiles(quantile_df: pd.DataFrame) -> dict[str, Any]:
    if quantile_df is None or quantile_df.empty:
        return {}
    median = pd.to_numeric(quantile_df["q0.5"], errors="coerce")
    return {
        "median_mean": round(float(median.mean()), 3),
        "median_min": round(float(median.min()), 3),
        "median_max": round(float(median.max()), 3),
        "horizon_count": int(quantile_df["horizon"].nunique()),
        "summary": (
            "The real MeteoAgents pipeline cleaned the uploaded NWP forecast, applied the trained "
            "PyTorch residual-correction model, and converted corrected ensemble members into quantiles."
        ),
    }


def run_real_pipeline(input_path: str | Path | None = None) -> dict[str, Any]:
    global latest_quantile_df

    root = _project_root()
    # IMPORTANT: the real pipeline must use the uploaded file.
    # We do not silently fall back to the 2026-05-01 demo file, because that makes
    # the dashboard look like it ignored the user's selected CSV.
    if input_path is None:
        input_path = latest_state.get("input_path")
    if not input_path:
        raise HTTPException(
            status_code=400,
            detail="No uploaded forecast CSV. Please upload a forecast file first.",
        )

    path = Path(input_path)
    if not path.is_absolute():
        path = root / path
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Uploaded forecast CSV not found: {path}")

    write_json_log("OrchestratorAgent", "real_pipeline_started", "running", {"input_path": str(path)})

    cleaned_df, dq_report = load_and_validate_forecast(path)
    reports: dict[str, Any] = {"data_quality": dq_report}
    if not dq_report.get("valid"):
        write_json_log("DataQualityAgent", "validate_forecast", "failed", dq_report)
        raise HTTPException(status_code=422, detail={"message": "Data quality failed", "reports": reports})
    write_json_log("DataQualityAgent", "validate_forecast", "success", dq_report)

    corrected_df, model_report = run_model_inference(cleaned_df, models_dir=root / "models", auto_train_if_missing=False)
    reports["model_inference"] = model_report
    if not model_report.get("valid"):
        write_json_log("ForecastCorrectionAgent", "run_pytorch_inference", "failed", model_report)
        raise HTTPException(status_code=422, detail={"message": "Model inference failed", "reports": reports})
    write_json_log("ForecastCorrectionAgent", "run_pytorch_inference", "success", model_report)

    quantile_df, quantile_report = create_quantile_forecast(corrected_df)
    reports["quantile"] = quantile_report
    if not quantile_report.get("valid"):
        write_json_log("QuantileReportAgent", "generate_quantiles", "failed", quantile_report)
        _clear_runtime_results()
        latest_state.update({"input_path": str(path), "uploaded_filename": latest_state.get("uploaded_filename")})
        raise HTTPException(status_code=422, detail={"message": "Quantile generation failed", "reports": reports})
    try:
        _validate_quantile_values_for_api(quantile_df)
    except HTTPException as e:
        write_json_log("QuantileReportAgent", "quantile_sanity_check", "failed", {"detail": e.detail})
        _clear_runtime_results()
        latest_state.update({"input_path": str(path), "uploaded_filename": latest_state.get("uploaded_filename")})
        raise
    write_json_log("QuantileReportAgent", "generate_quantiles", "success", quantile_report)

    forecast_id = _make_forecast_id(dq_report)
    forecast_date = None
    if not quantile_df.empty and "forecast_date" in quantile_df.columns:
        forecast_date = str(quantile_df["forecast_date"].iloc[0])
    elif dq_report.get("model_time"):
        forecast_date = str(dq_report.get("model_time"))[:10]

    latest_quantile_df = quantile_df.copy()
    latest_state.update(
        {
            "input_path": str(path),
            "forecast_date": forecast_date,
            "forecast_id": forecast_id,
            "reports": reports,
            "cleaned_preview": _safe_records(cleaned_df, 8),
            "corrected_preview": _safe_records(
                corrected_df[["valid_time", "leadtime_hours", "member", "t2m", "predicted_residual", "t2m_corrected"]],
                12,
            ),
            "quantiles": _safe_records(quantile_df),
            "export_path": None,
        }
    )
    if approval_state.get("forecast_id") != forecast_id:
        approval_state.update({"approved": False, "approved_by": None, "approved_at": None, "forecast_id": forecast_id})

    result = {
        "pipeline_version": PIPELINE_VERSION,
        "forecast_id": forecast_id,
        "generated_at": _now_label(),
        "region": "Vlinder Koninklijk Paleis Station - Belgium",
        "input_path": str(path),
        "uploaded_filename": latest_state.get("uploaded_filename"),
        "forecast_date": forecast_date,
        "reports": reports,
        "cleaned_preview": latest_state["cleaned_preview"],
        "corrected_preview": latest_state["corrected_preview"],
        "quantiles": latest_state["quantiles"],
        "analysis": _analysis_from_quantiles(quantile_df),
        "approval": approval_state.copy(),
        "model_artifacts": artifact_status(),
        "alerts": _alerts_from_reports(reports, approval_state, latest_state.get("export_path")),
        "monitoring": {
            "orchestrator_agent": "active",
            "data_quality_agent": "success",
            "forecast_correction_agent": "success",
            "quantile_report_agent": "success",
            "pytorch_model": "loaded",
            "logging": "enabled",
            "hitl_checkpoint": "approved" if approval_state["approved"] else "waiting",
            "data_source": "real_nwp_csv",
        },
    }
    write_json_log("OrchestratorAgent", "real_pipeline_finished", "success", {"forecast_id": forecast_id})
    return result


@app.get("/")
def home() -> dict[str, str]:
    return {
        "message": "MeteoAgents real pipeline API is running",
        "docs": "http://127.0.0.1:8000/docs",
        "forecast": "http://127.0.0.1:8000/forecast",
        "health": "http://127.0.0.1:8000/health",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    artifact = artifact_status()
    default_input = _default_input_path()
    return {
        "status": "healthy" if artifact["healthy"] and default_input.exists() else "warning",
        "time": _now_label(),
        "model_artifacts": artifact,
        "default_input_exists": default_input.exists(),
        "default_input_path": str(default_input),
        "current_input_path": latest_state.get("input_path"),
        "uploaded_filename": latest_state.get("uploaded_filename"),
        "forecast_date": latest_state.get("forecast_date"),
        "mode": "real_pipeline_csv",
        "pipeline_version": PIPELINE_VERSION,
    }


@app.post("/upload-forecast")
async def upload_forecast(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted.")
    target = _project_root() / "data" / "input" / "react_uploaded_forecast.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    content = await file.read()
    target.write_bytes(content)
    _clear_runtime_results()
    latest_state.update({
        "input_path": str(target),
        "uploaded_filename": file.filename,
    })
    try:
        preview = pd.read_csv(target, nrows=5)
        row_count = sum(1 for _ in target.open("r", encoding="utf-8", errors="ignore")) - 1
        columns = list(preview.columns)
    except Exception:
        row_count = None
        columns = []
    write_json_log("DataIngestionAgent", "forecast_file_uploaded", "success", {"filename": file.filename, "path": str(target)})
    return {
        "saved_path": str(target),
        "filename": file.filename,
        "size_bytes": len(content),
        "row_count_estimate": row_count,
        "columns": columns,
        "message": "Uploaded file is now the active forecast input for the next pipeline run.",
    }


@app.get("/forecast")
def get_forecast(input_path: str | None = None) -> dict[str, Any]:
    try:
        path = input_path or latest_state.get("input_path")
        return run_real_pipeline(path)
    except HTTPException:
        raise
    except Exception as e:
        write_json_log("ErrorAgent", "real_pipeline_failed", "failed", {"error": repr(e)})
        raise HTTPException(status_code=500, detail=repr(e)) from e


@app.post("/approve")
def approve_forecast(req: ApprovalRequest) -> dict[str, Any]:
    reviewer = req.reviewer.strip() or "Human reviewer"
    forecast_id = latest_state.get("forecast_id") or approval_state.get("forecast_id") or _make_forecast_id({})
    approval_state.update(
        {
            "approved": True,
            "approved_by": reviewer,
            "approved_at": _now_label(),
            "forecast_id": forecast_id,
        }
    )
    write_json_log("HumanReviewAgent", "forecast_approved", "success", approval_state)
    return approval_state


@app.post("/reset-approval")
def reset_approval(req: ResetApprovalRequest | None = None) -> dict[str, Any]:
    approval_state.update(
        {
            "approved": False,
            "approved_by": None,
            "approved_at": None,
            "forecast_id": req.forecast_id if req else latest_state.get("forecast_id"),
        }
    )
    write_json_log("HumanReviewAgent", "approval_reset", "success", approval_state)
    return approval_state


@app.post("/export")
def export_forecast(req: ExportRequest) -> dict[str, Any]:
    global latest_quantile_df
    if latest_quantile_df is None or latest_quantile_df.empty:
        raise HTTPException(status_code=400, detail="No quantile forecast is available. Run /forecast first.")
    if not approval_state.get("approved"):
        raise HTTPException(status_code=403, detail="Human approval is required before export.")
    output_path = Path(req.output_path)
    if not output_path.is_absolute():
        output_path = _project_root() / output_path
    saved_path, report = export_dataframe(latest_quantile_df, output_path)
    latest_state["export_path"] = str(saved_path) if saved_path else None
    status = "success" if report.get("valid") else "failed"
    write_json_log("ExportAgent", "export_quantile_csv", status, report)
    if not report.get("valid"):
        raise HTTPException(status_code=500, detail=report)
    return {"saved": True, "output_path": str(saved_path), "report": report}


@app.get("/download-output")
def download_output() -> FileResponse:
    path = latest_state.get("export_path")
    if not path or not Path(path).exists():
        raise HTTPException(status_code=404, detail="No exported CSV found. Export first.")
    return FileResponse(path=path, filename=Path(path).name, media_type="text/csv")



@app.post("/reset-state")
def reset_state() -> dict[str, Any]:
    """Reset runtime state without deleting uploaded/model files."""
    input_path = latest_state.get("input_path")
    uploaded_filename = latest_state.get("uploaded_filename")
    _clear_runtime_results()
    latest_state.update({"input_path": input_path, "uploaded_filename": uploaded_filename})
    write_json_log("OrchestratorAgent", "runtime_state_reset", "success", {"input_path": input_path})
    return {"reset": True, "input_path": input_path, "uploaded_filename": uploaded_filename, "pipeline_version": PIPELINE_VERSION}

@app.get("/logs")
def get_logs(limit: int = Query(40, ge=1, le=500)) -> dict[str, Any]:
    path = _project_root() / "logs" / "agent_logs.jsonl"
    if not path.exists():
        return {"logs": []}
    logs: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f.readlines()[-limit:]:
            try:
                logs.append(json.loads(line))
            except Exception:
                pass
    return {"logs": logs}
