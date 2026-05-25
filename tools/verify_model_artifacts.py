from __future__ import annotations

from pathlib import Path
import sys

import joblib
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.weather_mlp import WeatherMLP


def main() -> int:
    models_dir = ROOT / "models"
    required = [
        "pytorch_weather_mlp_model.pth",
        "weather_feature_columns.pkl",
        "weather_imputer.pkl",
        "weather_scaler.pkl",
        "weather_model_metadata.pkl",
    ]
    ok = True
    print("Checking model artifacts in", models_dir)
    for name in required:
        path = models_dir / name
        if not path.exists():
            print("MISSING", path)
            ok = False
        elif path.stat().st_size == 0:
            print("EMPTY", path)
            ok = False
        else:
            print("OK", name, path.stat().st_size, "bytes")
    if not ok:
        return 1
    try:
        feature_cols = joblib.load(models_dir / "weather_feature_columns.pkl")
        checkpoint = torch.load(models_dir / "pytorch_weather_mlp_model.pth", map_location="cpu", weights_only=False)
        model = WeatherMLP(
            input_dim=int(checkpoint["input_dim"]),
            hidden_dims=list(checkpoint.get("hidden_dims", [64, 32])),
            dropout=float(checkpoint.get("dropout", 0.1)),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        weight_sum = sum(float(torch.sum(torch.abs(p)).item()) for p in model.parameters())
        print("Feature count:", len(feature_cols))
        print("Model absolute weight sum:", weight_sum)
        if weight_sum == 0:
            print("FAILED: model weights are all zero")
            return 1
        print("Artifact verification passed.")
        return 0
    except Exception as e:
        print("FAILED:", repr(e))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
