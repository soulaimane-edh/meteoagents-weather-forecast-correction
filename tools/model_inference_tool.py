from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from models.weather_mlp import WeatherMLP
from tools.feature_utils import add_weather_features, convert_temperature_columns_if_needed
from tools.train_model_tool import train_and_export_model

REQUIRED_ARTIFACTS = [
    "pytorch_weather_mlp_model.pth",
    "weather_feature_columns.pkl",
    "weather_imputer.pkl",
    "weather_scaler.pkl",
]

# Safety limits for inference on new forecast files.
# The model predicts a local temperature residual in degrees Celsius.
# Residuals outside this range are physically suspicious for this task and
# usually mean the uploaded forecast is outside the training distribution.
MAX_ABS_SCALED_FEATURE = 8.0
MAX_ABS_RESIDUAL_C = 15.0
MIN_REASONABLE_T2M_C = -80.0
MAX_REASONABLE_T2M_C = 60.0


def _validate_artifacts(models_dir: Path) -> list[str]:
    errors: list[str] = []
    for name in REQUIRED_ARTIFACTS:
        path = models_dir / name
        if not path.exists():
            errors.append(f"Missing required model artifact: {path.resolve()}")
        elif path.stat().st_size == 0:
            errors.append(f"Required model artifact is empty: {path.resolve()}")
    return errors


def _load_checkpoint(model_path: Path) -> tuple[WeatherMLP, dict[str, Any]]:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, torch.nn.Module):
        checkpoint.eval()
        return checkpoint, {"loaded_as": "full_module"}
    if not isinstance(checkpoint, dict):
        raise ValueError("Unsupported PyTorch artifact format.")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint does not contain model_state_dict.")
    input_dim = int(checkpoint.get("input_dim"))
    hidden_dims = list(checkpoint.get("hidden_dims", [64, 32]))
    dropout = float(checkpoint.get("dropout", 0.1))
    model = WeatherMLP(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    weight_sum = sum(float(torch.sum(torch.abs(p)).item()) for p in model.parameters())
    if weight_sum == 0:
        raise ValueError("Loaded PyTorch model has all-zero weights.")
    return model, checkpoint


def run_model_inference(cleaned_df: pd.DataFrame, models_dir: str | Path = "models", auto_train_if_missing: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run trained PyTorch residual model on cleaned forecast rows."""
    models_dir = Path(models_dir)
    report: dict[str, Any] = {
        "tool": "model_inference_tool",
        "valid": False,
        "errors": [],
        "warnings": [],
        "rows_predicted": 0,
        "model_path": str((models_dir / "pytorch_weather_mlp_model.pth").resolve()),
        "model_file_size": None,
        "feature_count": None,
        "model_input_shape": None,
        "temperature_unit_conversion_applied": False,
        "missing_features_added_count": 0,
        "missing_features_added": [],
        "predicted_residual_min": None,
        "predicted_residual_max": None,
        "predicted_residual_mean": None,
        "t2m_corrected_min": None,
        "t2m_corrected_max": None,
        "raw_predicted_residual_min": None,
        "raw_predicted_residual_max": None,
        "raw_predicted_residual_mean": None,
        "scaled_feature_clip_applied": False,
        "scaled_feature_clip_count": 0,
        "residual_clip_applied": False,
        "residual_clip_count": 0,
    }
    try:
        artifact_errors = _validate_artifacts(models_dir)
        if artifact_errors and auto_train_if_missing:
            train_report = train_and_export_model(models_dir=models_dir)
            report["warnings"].append("Artifacts were missing, so training was attempted automatically.")
            report["training_report"] = train_report
            artifact_errors = _validate_artifacts(models_dir)
        if artifact_errors:
            report["errors"].extend(artifact_errors)
            return cleaned_df, report

        model_path = models_dir / "pytorch_weather_mlp_model.pth"
        report["model_file_size"] = int(model_path.stat().st_size)
        try:
            feature_cols = joblib.load(models_dir / "weather_feature_columns.pkl")
            imputer = joblib.load(models_dir / "weather_imputer.pkl")
            scaler = joblib.load(models_dir / "weather_scaler.pkl")
        except Exception as e:
            report["errors"].append(f"Could not load preprocessing artifacts from {models_dir.resolve()}: {repr(e)}")
            return cleaned_df, report
        try:
            metadata = joblib.load(models_dir / "weather_model_metadata.pkl") if (models_dir / "weather_model_metadata.pkl").exists() else {}
        except Exception as e:
            metadata = {}
            report["warnings"].append(f"Could not load optional metadata: {repr(e)}")
        try:
            model, checkpoint = _load_checkpoint(model_path)
        except Exception as e:
            report["errors"].append(f"Could not load PyTorch model {model_path.resolve()}: {repr(e)}")
            return cleaned_df, report

        df = cleaned_df.copy()
        df, converted = convert_temperature_columns_if_needed(df)
        report["temperature_unit_conversion_applied"] = bool(converted)
        if converted:
            report["warnings"].append("Converted temperature columns from Kelvin to Celsius.")
        df = add_weather_features(df)

        missing_features = [col for col in feature_cols if col not in df.columns]
        for col in missing_features:
            df[col] = np.nan
        report["missing_features_added"] = missing_features
        report["missing_features_added_count"] = len(missing_features)
        X_df = df[feature_cols].copy()
        X_imp = imputer.transform(X_df)
        X_scaled = scaler.transform(X_imp).astype(np.float32)

        # New forecast files can contain cumulative/seasonal values outside the
        # range seen during training. Without a guard, a neural network may
        # extrapolate and produce absurd residuals such as -100000 degrees.
        # Clipping standardized features is a common inference safety measure.
        scaled_clip_mask = np.abs(X_scaled) > MAX_ABS_SCALED_FEATURE
        if bool(np.any(scaled_clip_mask)):
            report["scaled_feature_clip_applied"] = True
            report["scaled_feature_clip_count"] = int(np.sum(scaled_clip_mask))
            report["warnings"].append(
                f"Clipped {int(np.sum(scaled_clip_mask))} standardized feature values to "
                f"[-{MAX_ABS_SCALED_FEATURE}, {MAX_ABS_SCALED_FEATURE}] to prevent out-of-distribution extrapolation."
            )
            X_scaled = np.clip(X_scaled, -MAX_ABS_SCALED_FEATURE, MAX_ABS_SCALED_FEATURE)

        report["feature_count"] = len(feature_cols)
        report["model_input_shape"] = list(X_scaled.shape)
        with torch.no_grad():
            pred_raw = model(torch.tensor(X_scaled)).detach().cpu().numpy().reshape(-1).astype(float)
        if pred_raw.size == 0:
            report["errors"].append("PyTorch model produced no predictions.")
            return cleaned_df, report
        if not np.all(np.isfinite(pred_raw)):
            report["errors"].append("PyTorch model produced NaN or infinite residual values.")
            return cleaned_df, report
        if np.allclose(pred_raw, 0.0):
            report["errors"].append("PyTorch model produced all-zero predicted_residual values. Real trained model required.")
            return cleaned_df, report

        report["raw_predicted_residual_min"] = float(np.nanmin(pred_raw))
        report["raw_predicted_residual_max"] = float(np.nanmax(pred_raw))
        report["raw_predicted_residual_mean"] = float(np.nanmean(pred_raw))

        residual_clip_mask = np.abs(pred_raw) > MAX_ABS_RESIDUAL_C
        pred = pred_raw.copy()
        if bool(np.any(residual_clip_mask)):
            report["residual_clip_applied"] = True
            report["residual_clip_count"] = int(np.sum(residual_clip_mask))
            report["warnings"].append(
                f"Clipped {int(np.sum(residual_clip_mask))} extreme predicted residual values to "
                f"[-{MAX_ABS_RESIDUAL_C}, {MAX_ABS_RESIDUAL_C}] °C. "
                "This prevents impossible temperatures when a forecast file is outside the training distribution."
            )
            pred = np.clip(pred, -MAX_ABS_RESIDUAL_C, MAX_ABS_RESIDUAL_C)

        df["predicted_residual"] = pred
        t2m_c = pd.to_numeric(df["t2m"], errors="coerce")
        df["t2m_corrected"] = t2m_c + df["predicted_residual"]
        if not np.all(np.isfinite(df["t2m_corrected"].to_numpy(dtype=float))):
            report["errors"].append("Corrected temperature contains NaN or infinite values.")
            return cleaned_df, report

        impossible_mask = (df["t2m_corrected"] < MIN_REASONABLE_T2M_C) | (df["t2m_corrected"] > MAX_REASONABLE_T2M_C)
        if bool(impossible_mask.any()):
            n_bad = int(impossible_mask.sum())
            report["warnings"].append(
                f"Clipped {n_bad} corrected temperatures to the meteorological safety range "
                f"[{MIN_REASONABLE_T2M_C}, {MAX_REASONABLE_T2M_C}] °C."
            )
            df["t2m_corrected"] = df["t2m_corrected"].clip(MIN_REASONABLE_T2M_C, MAX_REASONABLE_T2M_C)

        report["rows_predicted"] = int(len(df))
        report["predicted_residual_min"] = float(np.nanmin(pred))
        report["predicted_residual_max"] = float(np.nanmax(pred))
        report["predicted_residual_mean"] = float(np.nanmean(pred))
        report["t2m_corrected_min"] = float(df["t2m_corrected"].min())
        report["t2m_corrected_max"] = float(df["t2m_corrected"].max())
        report["valid"] = True
        return df, report
    except Exception as e:
        report["errors"].append(f"Unexpected model inference error: {repr(e)}")
        return cleaned_df, report
