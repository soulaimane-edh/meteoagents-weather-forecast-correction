Set-Location -LiteralPath $PSScriptRoot
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location -LiteralPath '$PSScriptRoot'; python -m uvicorn api:app --reload --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location -LiteralPath '$PSScriptRoot\frontend\frontend'; npm install; npm run dev"
Write-Host "Backend docs: http://127.0.0.1:8000/docs"
Write-Host "Frontend: http://localhost:5173"
