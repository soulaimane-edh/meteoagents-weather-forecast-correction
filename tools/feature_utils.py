from __future__ import annotations

import numpy as np
import pandas as pd

TEMP_COLS = ["t2m", "d2m", "skt", "st", "mx2t6", "mn2t6"]


def convert_temperature_columns_if_needed(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Convert known NWP temperature columns from Kelvin to Celsius when they look like Kelvin."""
    out = df.copy()
    if "t2m" not in out.columns:
        return out, False
    numeric_t2m = pd.to_numeric(out["t2m"], errors="coerce")
    if numeric_t2m.dropna().empty:
        return out, False
    looks_kelvin = float(numeric_t2m.median()) > 100
    if looks_kelvin:
        for col in TEMP_COLS:
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce") - 273.15
    return out, looks_kelvin


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the same simple derived features for training and inference."""
    out = df.copy()

    if "valid_time" in out.columns:
        out["valid_time"] = pd.to_datetime(out["valid_time"], errors="coerce")
        out["hour"] = out["valid_time"].dt.hour
        out["month"] = out["valid_time"].dt.month
        out["dayofyear"] = out["valid_time"].dt.dayofyear
        out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
        out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
        out["doy_sin"] = np.sin(2 * np.pi * out["dayofyear"] / 365.25)
        out["doy_cos"] = np.cos(2 * np.pi * out["dayofyear"] / 365.25)

    if "leadtime_hours" in out.columns:
        out["leadtime_days"] = pd.to_numeric(out["leadtime_hours"], errors="coerce") / 24

    if "u10" in out.columns and "v10" in out.columns:
        u = pd.to_numeric(out["u10"], errors="coerce")
        v = pd.to_numeric(out["v10"], errors="coerce")
        out["wind_speed_10m"] = np.sqrt(u ** 2 + v ** 2)

    if "t2m" in out.columns and "d2m" in out.columns:
        out["dewpoint_depression"] = pd.to_numeric(out["t2m"], errors="coerce") - pd.to_numeric(out["d2m"], errors="coerce")

    if "mx2t6" in out.columns and "mn2t6" in out.columns:
        out["temp_range_6h"] = pd.to_numeric(out["mx2t6"], errors="coerce") - pd.to_numeric(out["mn2t6"], errors="coerce")

    return out


def choose_feature_columns(df: pd.DataFrame) -> list[str]:
    """Select numeric NWP/time/derived features and exclude target/leakage/time identifiers."""
    excluded = {
        "obs_temp",
        "residual",
        "target_residual",
        "time_utc",
        "valid_time",
        "model_time",
        "Datum",
        "Tijd (UTC)",
        "Temperatuur",
    }
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [col for col in numeric_cols if col not in excluded]
