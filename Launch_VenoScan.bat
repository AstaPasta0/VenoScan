@echo off
title VenoScan - Clinical Snake Triage
cd /d "%~dp0"

set "NO_ALBUMENTATIONS_UPDATE=1"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
set "YOLO_CONFIG_DIR=%~dp0.cache\ultralytics"
set "TORCH_HOME=%~dp0.cache\torch"
set "HF_HOME=%~dp0.cache\huggingface"
set "TIMM_CACHE_DIR=%~dp0.cache\timm"
set "MPLCONFIGDIR=%~dp0.cache\matplotlib"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"

REM --- Fast path: if .venv already has core libraries installed, verify weights & run ---
if not exist ".venv\Scripts\python.exe" goto :first_setup
if exist ".venv\.venoscan_ready" goto :check_weights
".venv\Scripts\python.exe" -c "import torch, timm, ultralytics, albumentations, pytorch_grad_cam" >nul 2>nul
if errorlevel 1 goto :install_deps
echo ready > ".venv\.venoscan_ready"
goto :check_weights

:first_setup
echo ============================================================
echo  VenoScan First-Time Setup (Self-Contained, Zero Clutter)
echo  Everything installs strictly inside this folder.
echo ============================================================
echo.

set "SYS_PY="
py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 set "SYS_PY=py -3"
if defined SYS_PY goto :make_venv

python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 set "SYS_PY=python"
if defined SYS_PY goto :make_venv

echo [ERROR] Python 3.10+ was not found on this PC.
echo Please install Python 3.11 or 3.12 from https://www.python.org/downloads/
echo Check "Add python.exe to PATH" during installation, then double-click Launch_VenoScan.bat again.
pause
exit /b 1

:make_venv
echo [1/3] Creating local virtual environment (.venv)...
%SYS_PY% -m venv .venv
if errorlevel 1 goto :fail

:install_deps
echo [2/3] Installing PyTorch and dependencies inside .venv (first time only)...
".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade pip
if errorlevel 1 goto :fail

nvidia-smi >nul 2>nul
if errorlevel 1 goto :install_cpu

echo       NVIDIA GPU detected - installing CUDA 12.8 PyTorch...
".venv\Scripts\python.exe" -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128
if not errorlevel 1 (
    ".venv\Scripts\python.exe" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" >nul 2>nul
    if not errorlevel 1 goto :install_reqs
    echo       Driver requires older CUDA runtime - falling back to CUDA 12.4 PyTorch...
)
".venv\Scripts\python.exe" -m pip install --no-cache-dir --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124
if not errorlevel 1 (
    ".venv\Scripts\python.exe" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" >nul 2>nul
    if not errorlevel 1 goto :install_reqs
)
echo       CUDA runtime unavailable on this driver - falling back to CPU PyTorch...

:install_cpu
echo       Installing lightweight CPU PyTorch...
".venv\Scripts\python.exe" -m pip install --no-cache-dir --force-reinstall torch torchvision
if errorlevel 1 goto :fail

:install_reqs
".venv\Scripts\python.exe" -m pip install --no-cache-dir -r requirements.txt
if errorlevel 1 goto :fail
echo ready > ".venv\.venoscan_ready"

:check_weights
REM Always verify all 3 release weights (takes <50ms if valid; auto-repairs partial downloads)
echo [3/3] Verifying VenoScan release weights...
".venv\Scripts\python.exe" download_weights.py
if errorlevel 1 goto :fail

:run
echo Launching VenoScan...
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto :fail
exit /b 0

:fail
echo.
echo [ERROR] VenoScan encountered an error. Check the details above.
pause
exit /b 1