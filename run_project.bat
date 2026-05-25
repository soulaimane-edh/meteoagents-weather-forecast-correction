@echo off
cd /d %~dp0
start "MeteoAgents Backend" cmd /k "python -m uvicorn api:app --reload --port 8000"
start "MeteoAgents Frontend" cmd /k "cd frontend\frontend && npm install && npm run dev"
echo Backend: http://127.0.0.1:8000/docs
echo Frontend: http://localhost:5173
