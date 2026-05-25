@echo off
cd /d %~dp0
python -m uvicorn api:app --reload --port 8000
