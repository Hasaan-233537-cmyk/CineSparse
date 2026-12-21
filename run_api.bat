@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Run setup.bat first. & pause & exit /b 1)
echo Open http://localhost:8000/docs in your browser.
.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
pause
