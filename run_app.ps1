# IPL Cricket Match Win Prediction - PowerShell Launcher
$ErrorActionPreference = "Stop"
$projectDir = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  IPL Match Win Prediction - Starting..." -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# Activate venv
& "$projectDir\venv\Scripts\Activate.ps1"

# Run Flask app
Write-Host "[*] Launching Flask app on http://localhost:5000" -ForegroundColor Green
Write-Host "[*] Press Ctrl+C to stop" -ForegroundColor Yellow
Write-Host ""

python "$projectDir\app.py"
