@echo off
title Fire Detection System
cd /d "%~dp0"

echo ================================================
echo   FIRE DETECTION SYSTEM - Starting...
echo ================================================
echo.

REM ── Use venv310 directly (Python 3.10 with all packages installed) ────────────
set PYTHON="%~dp0venv310\Scripts\python.exe"

if not exist %PYTHON% (
    echo [ERROR] venv310 not found at: %~dp0venv310
    echo         Please run setup or check your virtual environment.
    pause
    exit /b 1
)

echo [setup] Using Python: %PYTHON%
echo.
%PYTHON% --version
echo.

REM ── Run the detector ──────────────────────────────────────────────────────────
%PYTHON% fire_detector.py

REM ── Keep window open on error ─────────────────────────────────────────────────
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo ================================================
    echo   ERROR: Script exited with code %ERRORLEVEL%
    echo ================================================
    echo.
    pause
)
