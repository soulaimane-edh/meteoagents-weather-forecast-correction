Set-Location -LiteralPath $PSScriptRoot
python -m uvicorn api:app --reload --port 8000
