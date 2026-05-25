from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.weather_mlp import WeatherMLP
from tools.feature_utils import add_weather_features, choose_feature_columns, convert_temperature_columns_if_needed


def _rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _load_vlinder(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        if len(df.columns) == 1:
            df = pd.read_csv(path, sep=";", engine="python")
    except Exception:
        df = pd.read_csv(path, sep=";", engine="python")
    df.columns = [str(c).strip().replace('"', '') for c in df.columns]
    if "time_utc" in df.columns:
        df["time_utc"] = pd.to_datetime(df["time_utc"], errors="coerce")
    elif "Datum" in df.columns and "Tijd (UTC)" in df.columns:
        df["time_utc"] = pd.to_datetime(df["Datum"].astype(str) + " " + df["Tijd (UTC)"].astype(str), errors="coerce")
    elif "Datum" in df.columns and "Tijd" in df.columns:
        df["time_utc"] = pd.to_datetime(df["Datum"].astype(str) + " " + df["Tijd"].astype(str), errors="coerce")
    else:
        raise ValueError("Vlinder file must contain time_utc or Datum + Tijd (UTC).")
    if "obs_temp" not in df.columns:
        if "Temperatuur" in df.columns:
            df = df.rename(columns={"Temperatuur": "obs_temp"})
        else:
            raise ValueError("Vlinder file must contain obs_temp or Temperatuur.")
    df["obs_temp"] = pd.to_numeric(df["obs_temp"], errors="coerce")
    df = df.dropna(subset=["time_utc", "obs_temp"]).copy()
    df = df[df["time_utc"].dt.hour.isin([0, 6, 12, 18])].copy()
    df = df.groupby("time_utc", as_index=False)["obs_temp"].mean()
    return df


def train_and_export_model(
    nwp_path: str | Path = "data/training/NWP_input.csv",
    vlinder_path: str | Path = "data/training/Vlinder_Koninklijk_Paleis_all_normalized.csv",
    models_dir: str | Path = "models",
    epochs: int = 5,
    batch_size: int = 256,
    learning_rate: float = 0.001,
) -> dict[str, Any]:
    """Train the real PyTorch residual model and export artifacts."""
    nwp_path = Path(nwp_path)
    vlinder_path = Path(vlinder_path)
    models_dir = Path(models_dir)
    report: dict[str, Any] = {
        "tool": "train_model_tool",
        "valid": False,
        "errors": [],
        "warnings": [],
        "baseline_mae": None,
        "model_mae": None,
        "baseline_rmse": None,
        "model_rmse": None,
        "baseline_r2": None,
        "model_r2": None,
        "artifacts_saved": [],
    }
    try:
        missing = [str(p) for p in [nwp_path, vlinder_path] if not p.exists()]
        if missing:
            report["errors"].append(f"Missing training data. Cannot train real model. Missing files: {missing}")
            return report

        nwp = pd.read_csv(nwp_path)
        nwp = nwp.rename(columns={"time": "valid_time", "number": "member"})
        nwp["valid_time"] = pd.to_datetime(nwp["valid_time"], errors="coerce")
        if "model_time" in nwp.columns:
            nwp["model_time"] = pd.to_datetime(nwp["model_time"], errors="coerce")
        nwp = nwp.dropna(subset=["valid_time"]).copy()
        if "leadtime_hours" not in nwp.columns:
            if "model_time" not in nwp.columns:
                raise ValueError("NWP training file needs leadtime_hours or model_time.")
            nwp["leadtime_hours"] = ((nwp["valid_time"] - nwp["model_time"]).dt.total_seconds() / 3600).round().astype(int)
        nwp = nwp[(nwp["leadtime_hours"] >= 6) & (nwp["leadtime_hours"] <= 168)].copy()
        nwp, converted = convert_temperature_columns_if_needed(nwp)
        if converted:
            report["warnings"].append("Converted NWP temperature columns from Kelvin to Celsius.")

        vlinder = _load_vlinder(vlinder_path)
        data = nwp.merge(vlinder, left_on="valid_time", right_on="time_utc", how="inner")
        if data.empty:
            report["errors"].append("NWP and Vlinder training data did not merge. Check timestamps.")
            return report

        data = add_weather_features(data)
        data["residual"] = data["obs_temp"] - data["t2m"]
        feature_cols = choose_feature_columns(data)
        if "t2m" not in feature_cols:
            report["errors"].append("t2m is not in feature columns after preprocessing.")
            return report

        data = data.sort_values("valid_time").reset_index(drop=True)
        unique_times = np.array(sorted(data["valid_time"].dropna().unique()))
        if len(unique_times) < 10:
            report["errors"].append("Not enough unique timestamps for time-based split.")
            return report
        train_end = unique_times[int(len(unique_times) * 0.70)]
        val_end = unique_times[int(len(unique_times) * 0.85)]
        train_df = data[data["valid_time"] <= train_end].copy()
        val_df = data[(data["valid_time"] > train_end) & (data["valid_time"] <= val_end)].copy()
        test_df = data[data["valid_time"] > val_end].copy()
        if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
            report["errors"].append("Time split created an empty train/validation/test set.")
            return report

        X_train = train_df[feature_cols]
        X_val = val_df[feature_cols]
        X_test = test_df[feature_cols]
        y_train = train_df["residual"].to_numpy(dtype=np.float32)
        y_val = val_df["residual"].to_numpy(dtype=np.float32)
        y_test = test_df["residual"].to_numpy(dtype=np.float32)

        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        X_train_imp = imputer.fit_transform(X_train)
        X_val_imp = imputer.transform(X_val)
        X_test_imp = imputer.transform(X_test)
        X_train_scaled = scaler.fit_transform(X_train_imp).astype(np.float32)
        X_val_scaled = scaler.transform(X_val_imp).astype(np.float32)
        X_test_scaled = scaler.transform(X_test_imp).astype(np.float32)

        torch.manual_seed(42)
        model = WeatherMLP(input_dim=X_train_scaled.shape[1], hidden_dims=[64, 32], dropout=0.1)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        loss_fn = nn.MSELoss()
        train_ds = TensorDataset(torch.tensor(X_train_scaled), torch.tensor(y_train))
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        best_val = float("inf")
        best_state = None
        patience = 8
        bad_epochs = 0
        for _epoch in range(epochs):
            model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                val_pred = model(torch.tensor(X_val_scaled)).numpy()
            val_loss = mean_squared_error(y_val, val_pred)
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
            if bad_epochs >= patience:
                break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pred_residual = model(torch.tensor(X_test_scaled)).numpy()
        if np.allclose(pred_residual, 0.0):
            report["errors"].append("Training produced all-zero predictions. This is not accepted.")
            return report
        corrected = test_df["t2m"].to_numpy() + pred_residual
        baseline = test_df["t2m"].to_numpy()
        obs = test_df["obs_temp"].to_numpy()
        report["baseline_mae"] = float(mean_absolute_error(obs, baseline))
        report["model_mae"] = float(mean_absolute_error(obs, corrected))
        report["baseline_rmse"] = _rmse(obs, baseline)
        report["model_rmse"] = _rmse(obs, corrected)
        report["baseline_r2"] = float(r2_score(obs, baseline))
        report["model_r2"] = float(r2_score(obs, corrected))

        weights_sum = sum(float(torch.sum(torch.abs(p)).item()) for p in model.parameters())
        if weights_sum == 0:
            report["errors"].append("Model weights are all zero after training.")
            return report

        models_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "input_dim": X_train_scaled.shape[1],
            "hidden_dims": [64, 32],
            "dropout": 0.1,
            "target": "obs_temp - t2m",
            "prediction_rule": "t2m_corrected = t2m + predicted_residual",
        }
        metadata = {
            "model_type": "PyTorch MLP residual correction",
            "target": "obs_temp - t2m",
            "prediction_rule": "t2m_corrected = t2m + predicted_residual",
            "features": feature_cols,
            "input_dim": X_train_scaled.shape[1],
            "hidden_dims": [64, 32],
            "dropout": 0.1,
            "train_rows": int(len(train_df)),
            "validation_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "baseline_mae": report["baseline_mae"],
            "model_mae": report["model_mae"],
            "baseline_rmse": report["baseline_rmse"],
            "model_rmse": report["model_rmse"],
            "baseline_r2": report["baseline_r2"],
            "model_r2": report["model_r2"],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        artifact_paths = {
            "pytorch_weather_mlp_model.pth": models_dir / "pytorch_weather_mlp_model.pth",
            "weather_feature_columns.pkl": models_dir / "weather_feature_columns.pkl",
            "weather_imputer.pkl": models_dir / "weather_imputer.pkl",
            "weather_scaler.pkl": models_dir / "weather_scaler.pkl",
            "weather_model_metadata.pkl": models_dir / "weather_model_metadata.pkl",
        }
        torch.save(checkpoint, artifact_paths["pytorch_weather_mlp_model.pth"])
        joblib.dump(feature_cols, artifact_paths["weather_feature_columns.pkl"])
        joblib.dump(imputer, artifact_paths["weather_imputer.pkl"])
        joblib.dump(scaler, artifact_paths["weather_scaler.pkl"])
        joblib.dump(metadata, artifact_paths["weather_model_metadata.pkl"])
        report["artifacts_saved"] = [str(p) for p in artifact_paths.values()]
        report["valid"] = True
        return report
    except Exception as e:
        report["errors"].append(f"Unexpected training error: {repr(e)}")
        return report
