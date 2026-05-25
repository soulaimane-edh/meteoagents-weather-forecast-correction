# MeteoAgents

MeteoAgents is a weather forecast correction system built around a real NWP forecast CSV, a trained PyTorch residual-correction model, and a small multi-agent workflow. The project includes both a command-line workflow and a React/FastAPI dashboard for demonstration.

## What the system does

The system takes a forecast file from a numerical weather prediction model and produces a local probabilistic temperature forecast.

```text
NWP forecast CSV
   -> data quality checks
   -> PyTorch residual correction model
   -> corrected ensemble temperatures
   -> quantile forecast table
   -> human approval
   -> final CSV export
```

The neural network predicts the forecast error:

```text
predicted_residual = observed_temperature - raw_t2m
corrected_temperature = raw_t2m + predicted_residual
```

Historical station observations are used during training only. At prediction time, the system uses the uploaded NWP forecast features.

## Main components

| Component | Role |
|---|---|
| FastAPI backend | Exposes the real pipeline to the dashboard |
| React frontend | Upload, monitor, approve and export forecasts |
| Data Quality Agent | Validates forecast files and reports issues |
| Forecast Correction Agent | Runs the trained PyTorch model |
| Quantile Report Agent | Builds the probabilistic forecast table |
| Orchestrator Agent | Controls the workflow and stops on failures |
| Optional LLM summary | Summarizes reports and warnings only |

## Repository layout

```text
agents/             Agent classes
api.py              FastAPI backend for the dashboard
frontend/frontend/  React + Vite dashboard
models/             PyTorch model and preprocessing artifacts
tools/              Data cleaning, inference, quantile, export and logging tools
data/input/         Forecast CSV files used for testing
data/training/      Training data used for the PyTorch model
logs/               Sample JSONL log format
reports/            Report and demo notes
main.py             Command-line workflow
```

## Requirements

Python 3.10+ is recommended. Node.js is required for the React dashboard.

Install Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the command-line pipeline

```powershell
python main.py --input data/input/Forecast_20260501_0000.csv --output data/output/forecast_submission.csv --auto-approve
```

The expected output is a CSV with these columns:

```text
forecast_date,target,horizon,q0.025,q0.25,q0.5,q0.75,q0.975
```

## Run the web dashboard

Start the backend:

```powershell
python -m uvicorn api:app --reload --port 8000
```

Open a second terminal and start the frontend:

```powershell
cd frontend/frontend
npm install
npm run dev
```

Open the browser URL printed by Vite, usually:

```text
http://localhost:5173
```

Dashboard steps:

1. Upload a forecast CSV.
2. Run the real pipeline.
3. Inspect the data quality report.
4. Check PyTorch correction metrics.
5. Review the quantile forecast table.
6. Approve the forecast.
7. Export and download the final CSV.

## Optional LLM summary

The LLM is optional and is not used for weather prediction. It only summarizes reports and warnings. Copy `.env.example` to `.env` and add an OpenRouter key if you want to enable it.

```text
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=replace_with_your_key
OPENROUTER_MODEL=deepseek/deepseek-chat-v3-0324:free
```

The PyTorch model remains the forecasting model even when the LLM is disabled.

## Model artifacts

The `models/` folder contains the trained model and preprocessing files:

```text
pytorch_weather_mlp_model.pth
weather_feature_columns.pkl
weather_imputer.pkl
weather_scaler.pkl
weather_model_metadata.pkl
```

Check them with:

```powershell
python tools/verify_model_artifacts.py
```

## Data and example results

The repository includes the files used during the final tests:

```text
data/input/Forecast_20260417_0000.csv
data/input/Forecast_20260501_0000.csv
data/output/20260417_Daft_punk_results.csv
data/output/20260501_Daft_punk_results.csv
data/training/NWP_input.csv
data/training/Vlinder_Koninklijk_Paleis_all_normalized.csv
```

`NWP_input.csv` is larger than 100 MB, so Git LFS is recommended when pushing to GitHub. The repository already contains `.gitattributes` rules for model artifacts and training CSV files. More details are in `docs/DATA_FILES.md`.

## Notes for GitHub submission

Do not commit `.env`, `.venv`, `node_modules`, runtime logs, or temporary uploaded files. The `.gitignore` file already excludes them.

A short GitHub guide is available in:

```text
docs/GITHUB_SUBMISSION_GUIDE.md
```
