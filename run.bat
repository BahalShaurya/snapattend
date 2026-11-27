@echo off
rem SnapAttend launcher.
rem   run.bat                     start the app (first run also installs everything)
rem   run.bat -m src.enroll       run any project command with the project's Python
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"

if exist "%PY%" goto :check
echo Creating virtual environment...
py -3.11 -m venv .venv 2>nul || py -3 -m venv .venv 2>nul || python -m venv .venv
if not exist "%PY%" goto :nopython

:check
"%PY%" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 goto :oldpython

if exist ".venv\installed.flag" goto :models
echo Installing packages (internet needed, first run only)...
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :failed
echo ok> ".venv\installed.flag"

:models
"%PY%" -m src.download_models
if errorlevel 1 goto :failed

if "%~1"=="" goto :app
"%PY%" %*
exit /b %errorlevel%

:app
"%PY%" -m streamlit run app.py
if errorlevel 1 goto :failed
exit /b 0

:nopython
echo Python was not found. Install Python 3.11 (64-bit) from python.org and tick "Add python.exe to PATH".
goto :failed
:oldpython
echo Python 3.10 or newer is required. Delete the .venv folder after installing it.
:failed
echo Setup or launch failed. See Troubleshooting in README.md.
pause
exit /b 1
