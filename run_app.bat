@echo off
title IPL Cricket Match Win Prediction - Web App
echo ============================================
echo   IPL Match Win Prediction - Starting...
echo ============================================
echo.

:: Activate the virtual environment
call "%~dp0venv\Scripts\activate.bat"

:: Run the Flask web app
echo [*] Launching Flask app on http://localhost:5000
echo [*] Press Ctrl+C to stop
echo.
python "%~dp0app.py"

:: Keep window open if there was an error
if errorlevel 1 (
    echo.
    echo [ERROR] App exited with an error. See above for details.
    pause
)
