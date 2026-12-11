# Starts the FastAPI backend (port 8000) and the Vite dev server (port 5173).
# Usage:  .\scripts\run_dev.ps1            # real models
#         .\scripts\run_dev.ps1 -Mock      # no VLM (UI / pipeline development without GPU)
param([switch]$Mock)

$root = Split-Path -Parent $PSScriptRoot
if ($Mock) { $env:FOVEAL_LOAD_VLM = "false" }
$env:PYTHONPATH = "$root\backend"

Start-Process -NoNewWindow -FilePath "$root\.venv\Scripts\python.exe" `
  -ArgumentList "-m", "uvicorn", "app.api.main:app", "--host", "127.0.0.1", "--port", "8000" `
  -WorkingDirectory "$root\backend"

Push-Location "$root\frontend"
npm run dev
Pop-Location
