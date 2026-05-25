import torch
import pandas as pd
import joblib

from models.weather_mlp import WeatherMLP

# =========================
# LOAD PREPROCESSING FILES
# =========================
feature_cols = joblib.load(
    "models/weather_feature_columns.pkl"
)

scaler = joblib.load(
    "models/weather_scaler.pkl"
)

imputer = joblib.load(
    "models/weather_imputer.pkl"
)

# =========================
# LOAD CHECKPOINT
# =========================
checkpoint = torch.load(
    "models/pytorch_weather_mlp_model.pth",
    map_location=torch.device("cpu")
)

# =========================
# MODEL PARAMETERS
# =========================
input_dim = checkpoint["input_dim"]

hidden_dims = checkpoint.get("hidden_dims", [64, 32])

dropout = checkpoint.get("dropout", 0.3)

# =========================
# REBUILD MODEL
# =========================
model = WeatherMLP(
    input_dim=input_dim,
    hidden_dims=hidden_dims,
    dropout=dropout
)

# =========================
# LOAD TRAINED WEIGHTS
# =========================
model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

# =========================
# PREDICTION FUNCTION
# =========================
def predict_temperature(features_dict):

    # dataframe
    df = pd.DataFrame([features_dict])

    # ensure all columns exist
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0

    # reorder columns
    df = df[feature_cols]

    # preprocessing
    df = imputer.transform(df)

    df = scaler.transform(df)

    # tensor conversion
    x = torch.tensor(df, dtype=torch.float32)

    # prediction
    with torch.no_grad():
        prediction = model(x).item()

    return round(prediction, 2)