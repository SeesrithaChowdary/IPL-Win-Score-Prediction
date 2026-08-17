@echo off
title IPL Cricket Match Win Prediction - Full Pipeline
echo ============================================
echo   IPL Match Win Prediction - Full Pipeline
echo   (This will retrain all models)
echo ============================================
echo.

:: Activate the virtual environment
call "%~dp0venv\Scripts\activate.bat"

:: Run the main pipeline
echo [*] Starting full ML/DL pipeline...
echo [*] This may take several minutes.
echo.
python "%~dp0main.py"

:: Keep window open to see results
echo.
echo ============================================
echo   Pipeline finished. Press any key to close.
echo ============================================
pause
