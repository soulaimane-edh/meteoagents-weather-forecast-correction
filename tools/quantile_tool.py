from __future__ import annotations

from typing import Any

import pandas as pd


def create_quantile_forecast(corrected_df: pd.DataFrame, forecast_date: str | None = None, target: str = "t2m") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create final probabilistic forecast CSV table."""
    report: dict[str, Any] = {
        "tool": "quantile_tool",
        "valid": False,
        "errors": [],
        "warnings": [],
        "row_count": 0,
        "horizon_min": None,
        "horizon_max": None,
        "expected_horizon_count": 28,
        "actual_horizon_count": 0,
    }
    try:
        required = ["leadtime_hours", "t2m_corrected"]
        missing = [c for c in required if c not in corrected_df.columns]
        if missing:
            report["errors"].append(f"Missing columns for quantile generation: {missing}")
            return pd.DataFrame(), report
        df = corrected_df.copy()
        df = df[(df["leadtime_hours"] >= 6) & (df["leadtime_hours"] <= 168)].copy()
        if forecast_date is None:
            if "model_time" in df.columns:
                forecast_date = pd.to_datetime(df["model_time"].iloc[0]).strftime("%Y-%m-%d")
            else:
                forecast_date = pd.to_datetime(df["valid_time"].min()).strftime("%Y-%m-%d")
        q = df.groupby("leadtime_hours")["t2m_corrected"].quantile([0.025, 0.25, 0.5, 0.75, 0.975]).unstack().reset_index()
        q = q.rename(columns={
            "leadtime_hours": "horizon",
            0.025: "q0.025",
            0.25: "q0.25",
            0.5: "q0.5",
            0.75: "q0.75",
            0.975: "q0.975",
        })
        q.insert(0, "target", target)
        q.insert(0, "forecast_date", forecast_date)
        q = q[["forecast_date", "target", "horizon", "q0.025", "q0.25", "q0.5", "q0.75", "q0.975"]]
        q = q.sort_values("horizon").reset_index(drop=True)

        # Final safety check: final temperature quantiles should be realistic
        # Celsius values. This catches accidental use of scaled tensors, raw
        # residuals, or corrupted corrected temperature columns.
        quantile_cols = ["q0.025", "q0.25", "q0.5", "q0.75", "q0.975"]
        q_values = q[quantile_cols].apply(pd.to_numeric, errors="coerce")
        if q_values.isna().any().any():
            report["errors"].append("Quantile table contains NaN values.")
            return pd.DataFrame(), report
        q_min = float(q_values.min().min()) if len(q_values) else None
        q_max = float(q_values.max().max()) if len(q_values) else None
        report["quantile_min"] = q_min
        report["quantile_max"] = q_max
        if q_min is not None and (q_min < -80 or q_max > 60):
            report["errors"].append(
                f"Impossible temperature quantiles detected: min={q_min}, max={q_max}. "
                "Check model inference and temperature unit conversion."
            )
            return pd.DataFrame(), report
        report["row_count"] = int(len(q))
        report["actual_horizon_count"] = int(q["horizon"].nunique())
        if len(q):
            report["horizon_min"] = int(q["horizon"].min())
            report["horizon_max"] = int(q["horizon"].max())
        expected = list(range(6, 169, 6))
        actual = q["horizon"].astype(int).tolist()
        if actual != expected:
            report["warnings"].append("Horizon list is not exactly 6, 12, ..., 168.")
        report["valid"] = len(report["errors"]) == 0
        return q, report
    except Exception as e:
        report["errors"].append(f"Unexpected quantile error: {repr(e)}")
        return pd.DataFrame(), report
