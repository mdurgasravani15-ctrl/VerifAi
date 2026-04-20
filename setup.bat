@echo off
echo ================================
echo   VerifAI - First Time Setup
echo ================================
echo.

echo [1/3] Creating virtual environment...
python -m venv .venv

echo [2/3] Installing dependencies...
.venv\Scripts\python.exe -m pip install --quiet flask flask-login requests beautifulsoup4 PyPDF2 scikit-learn pandas numpy werkzeug

echo [3/3] Training models...
.venv\Scripts\python.exe train_model.py

echo.
echo Setup complete! Run start.bat to launch the app.
pause
