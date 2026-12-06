@echo off
REM Opens the project dashboard in your browser (http://localhost:8501). Close this window to stop it.
cd /d "%~dp0"
if exist ".venv\Scripts\activate.bat" call ".venv\Scripts\activate.bat"
python -m streamlit run dashboard.py
pause
