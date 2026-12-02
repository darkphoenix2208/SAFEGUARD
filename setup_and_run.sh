#!/bin/bash
set -e
# SAFEGUARD AI - Quick Setup and Run Script
# This script sets up the environment and runs the application

echo "============================================================"
echo " SAFEGUARD AI - Construction Site Safety Surveillance"
echo "============================================================"
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed or not in PATH"
    echo "Please install Python 3.13"
    exit 1
fi

echo "[1/4] Python detected:"
python3 --version
echo ""

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "[2/4] Creating virtual environment..."
    python3 -m venv venv
    echo "Virtual environment created!"
else
    echo "[2/4] Virtual environment already exists"
fi
echo ""

# Activate virtual environment
echo "[3/4] Activating virtual environment..."
source venv/bin/activate
echo ""

# Install dependencies
echo "[4/4] Installing dependencies..."
echo "This may take a few minutes..."
echo ""
pip install -r requirements.txt
pip install -r documentations/requirements.txt
echo ""

echo "============================================================"
echo " Installation Complete!"
echo "============================================================"
echo ""
echo "Choose an option:"
echo "  1. Run Main App (Enhanced Detector - Port 8080)"
echo "  2. Run Alternative App (Port 5000)"
echo "  3. Run Tests"
echo "  4. Exit"
echo ""
read -p "Enter your choice (1-4): " choice

case $choice in
    1)
        echo ""
        echo "Starting SAFEGUARD Main App on http://localhost:8080"
        echo "Press Ctrl+C to stop the server"
        echo ""
        python3 app.py
        ;;
    2)
        echo ""
        echo "Starting SAFEGUARD Alternative App on http://localhost:5000"
        echo "Press Ctrl+C to stop the server"
        echo ""
        python3 app2.py
        ;;
    3)
        echo ""
        echo "Running test suite..."
        pytest tests/ -v
        echo ""
        read -p "Press Enter to continue..."
        ;;
    *)
        echo ""
        echo "Exiting..."
        exit 0
        ;;
esac
