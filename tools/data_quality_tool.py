from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def load_and_validate_forecast(input_path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and validate one NWP forecast CSV file."""
    path = Path(input_path)
    report: dict[str, Any] = {
        "tool": "data_quality_tool",
        "input_path": str(path),
        "valid": False,
        "errors": [],
        "warnings": [],
        "row_count_original": 0,
        "row_count_cleaned": 0,
        "removed_leadtime_0_rows": 0,
        "duplicate_rows": 0,
        "missing_values": {},
        "model_time": None,
        "leadtime_min": None,
        "leadtime_max": None,
        "columns": [],
    }
    try:
        if not path.exists():
            report["errors"].append(f"Forecast file does not exist: {path.resolve()}")
            return pd.DataFrame(), report
        df = pd.read_csv(path)
        report["row_count_original"] = len(df)
        df = df.rename(columns={"time": "valid_time", "number": "member"})
        if "valid_time" not in df.columns:
            report["errors"].append("Required time column missing: expected 'valid_time' or 'time'.")
            return df, report
        df["valid_time"] = pd.to_datetime(df["valid_time"], errors="coerce")
        if df["valid_time"].isna().any():
            report["errors"].append("Some valid_time values could not be parsed.")
            return df, report

        if "model_time" in df.columns:
            df["model_time"] = pd.to_datetime(df["model_time"], errors="coerce")
            model_time = df["model_time"].dropna().min()
        else:
            model_time = df["valid_time"].min()
            df["model_time"] = model_time
        if pd.isna(model_time):
            report["errors"].append("Could not infer model_time.")
            return df, report
        report["model_time"] = model_time.isoformat()

        df["leadtime_hours"] = ((df["valid_time"] - model_time).dt.total_seconds() / 3600).round().astype(int)
        before = len(df)
        df = df[(df["leadtime_hours"] >= 6) & (df["leadtime_hours"] <= 168)].copy()
        report["removed_leadtime_0_rows"] = before - len(df)

        required = ["valid_time", "member", "leadtime_hours", "t2m"]
        missing_required = [col for col in required if col not in df.columns]
        if missing_required:
            report["errors"].append(f"Missing required columns: {missing_required}")
            return df, report

        duplicate_rows = int(df.duplicated().sum())
        report["duplicate_rows"] = duplicate_rows
        if duplicate_rows > 0:
            report["warnings"].append("Duplicate rows were found and removed.")
            df = df.drop_duplicates().copy()

        missing = df.isna().sum()
        missing = missing[missing > 0].sort_values(ascending=False)
        if len(missing) > 0:
            report["warnings"].append("Missing values were found in the cleaned dataframe.")
            report["missing_values"] = {str(k): int(v) for k, v in missing.items()}

        report["row_count_cleaned"] = len(df)
        report["leadtime_min"] = int(df["leadtime_hours"].min()) if len(df) else None
        report["leadtime_max"] = int(df["leadtime_hours"].max()) if len(df) else None
        report["columns"] = list(df.columns)
        if len(df) == 0:
            report["errors"].append("No rows remain after filtering horizons 6 to 168.")
            return df, report
        report["valid"] = len(report["errors"]) == 0
        return df.reset_index(drop=True), report
    except Exception as e:
        report["errors"].append(f"Unexpected data quality error: {repr(e)}")
        return pd.DataFrame(), report
