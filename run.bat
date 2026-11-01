@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"

if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else (
    set "PY=python"
)

"%PY%" -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo.
    echo Streamlit is not installed for this Python interpreter.
    echo.
    echo Run:
    echo     "%PY%" -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

echo Starting CivicLens...
echo Press Ctrl+C in this window or use Exit CivicLens in the app to stop the server.
echo.
"%PY%" -m streamlit run app.py
if errorlevel 1 pause
