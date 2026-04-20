@echo off
echo ================================
echo   VerifAI - Starting Server
echo ================================
echo.
echo Opening http://127.0.0.1:5000 ...
start http://127.0.0.1:5000
.venv\Scripts\python.exe app.py
pause
