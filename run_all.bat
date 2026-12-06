@echo off
REM Double-click this file, or run "run_all.bat" in a terminal in this folder.
REM Extra options are passed through, e.g.  run_all.bat --from 06   or   run_all.bat --seeds 2
cd /d "%~dp0"
if exist ".venv\Scripts\activate.bat" call ".venv\Scripts\activate.bat"
python run_all.py %*
pause
