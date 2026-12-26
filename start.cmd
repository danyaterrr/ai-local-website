@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=.venv\Scripts\python.exe"
if not exist "%PYTHON%" if exist "..\..\..\.venv\Scripts\python.exe" set "PYTHON=..\..\..\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo Python environment is missing. See README.md for setup.
  exit /b 1
)
if not exist "models\local\joint.joblib" (
  echo Local model is missing. See docs\JOINT_CEFR.md for setup.
  exit /b 1
)
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
"%PYTHON%" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
