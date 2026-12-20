@echo off
cd /d "%~dp0"
if not exist .venv (
  py -3 -m venv .venv || goto :fail
  .venv\Scripts\python -m pip install -r requirements.txt || goto :fail
)
.venv\Scripts\python -m friday %*
exit /b
:fail
echo Setup failed. Install Python 3.10+ from python.org and try again.
pause
