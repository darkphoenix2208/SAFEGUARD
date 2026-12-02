@echo off
REM SAFEGUARD AI - Quick Setup and Run Script
REM This script sets up the environment and runs the application

echo ============================================================
echo  SAFEGUARD AI - Construction Site Safety Surveillance
echo ============================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.13
    pause
    exit /b 1
)

echo [1/4] Python detected:
python --version
echo.

REM Create virtual environment if it doesn't exist
if not exist "venv" (
    echo [2/4] Creating virtual environment...
    python -m venv venv
    echo Virtual environment created!
) else (
    echo [2/4] Virtual environment already exists
)
echo.

REM Activate virtual environment
echo [3/4] Activating virtual environment...
call venv\Scripts\activate.bat
echo.

REM Install dependencies
echo [4/4] Installing dependencies...
echo This may take a few minutes...
echo.
pip install -r requirements.txt || exit /b 1
pip install -r documentations\requirements.txt || exit /b 1
echo.

echo ============================================================
echo  Installation Complete!
echo ============================================================
echo.
echo Choose an option:
echo   1. Run Main App (Enhanced Detector - Port 8080)
echo   2. Run Alternative App (Port 5000)
echo   3. Run Tests
echo   4. Exit
echo.
set /p choice="Enter your choice (1-4): "

if "%choice%"=="1" (
    echo.
    echo Starting SAFEGUARD Main App on http://localhost:8080
    echo Press Ctrl+C to stop the server
    echo.
    python app.py
) else if "%choice%"=="2" (
    echo.
    echo Starting SAFEGUARD Alternative App on http://localhost:5000
    echo Press Ctrl+C to stop the server
    echo.
    python app2.py
) else if "%choice%"=="3" (
    echo.
    echo Running test suite...
    pytest tests/ -v
    echo.
    pause
) else (
    echo.
    echo Exiting...
    exit /b 0
)

pause
