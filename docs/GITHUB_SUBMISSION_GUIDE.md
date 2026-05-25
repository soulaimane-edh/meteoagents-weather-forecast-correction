# GitHub submission guide

This guide prepares the project for a clean GitHub submission.

## 1. Use the final folder

Use the folder that contains `api.py`, `main.py`, `agents/`, `tools/`, `models/`, `frontend/`, and this `README.md`.

## 2. Check that secrets are not included

The repository should include `.env.example`, not `.env`.

```powershell
dir .env
```

If `.env` exists locally, keep it on your computer only. It is ignored by Git.

## 3. Install and test before pushing

Backend test:

```powershell
python -m pip install -r requirements.txt
python -m py_compile api.py main.py
python main.py --input data/input/Forecast_20260501_0000.csv --output data/output/test_submission.csv --auto-approve
```

Frontend test:

```powershell
python -m uvicorn api:app --reload --port 8000
```

In another terminal:

```powershell
cd frontend/frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## 4. Create the GitHub repository

Create a new repository on GitHub, for example:

```text
meteoagents-weather-forecast-correction
```

Do not initialize with another README if this project already has one.

## 5. Push the project

```powershell
git init
git add .
git commit -m "Initial MeteoAgents project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/meteoagents-weather-forecast-correction.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username.

## 6. If GitHub rejects a large file

Install Git LFS and track model files:

```powershell
git lfs install
git lfs track "*.pth"
git lfs track "*.pkl"
git add .gitattributes
git add .
git commit -m "Track model artifacts"
git push -u origin main
```

## 7. Final checklist

- README opens correctly on GitHub.
- No `.env` file appears in the repository.
- `models/` contains the PyTorch artifacts.
- `frontend/frontend/package.json` exists.
- `api.py` exposes FastAPI endpoints.
- The sample forecast CSV is present in `data/input/`.
- Runtime output files are not committed.


## Large data files

This project includes the real training data and example forecast/result files. One file is larger than the normal GitHub file limit:

```text
data/training/NWP_input.csv
```

Use Git LFS before the first commit:

```powershell
git lfs install
git lfs track "models/*.pth"
git lfs track "models/*.pkl"
git lfs track "data/training/*.csv"
git add .gitattributes
```

Then continue with the normal Git commands.
