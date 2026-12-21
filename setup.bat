@echo off
cd /d "%~dp0"
python -m venv .venv || goto :fail
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip || goto :fail
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu || goto :fail
python -m pip install -r requirements.txt || goto :fail
echo Setup completed. Copy the MovieLens files into data and run run_app.bat.
pause
exit /b 0
:fail
echo Setup failed. Check Python installation and internet connection.
pause
exit /b 1
