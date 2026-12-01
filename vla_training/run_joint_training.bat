@echo off
rem SmolVLA joint training - Windows. Double-click, or run from a terminal with options.
rem Needs an NVIDIA driver (560 or newer) and internet for the first run. Sets up everything in
rem .venv inside this folder with EXACT versions, whatever is installed on the system:
rem   uv 0.11.19 -> Python 3.12.0 -> torch 2.11.0 + torchvision 0.26.0 (CUDA 12.6 build)
rem   -> lerobot 0.6.1 + transformers 5.5.4 + all their dependencies pinned in requirements_joint.txt
setlocal
cd /d "%~dp0.."
set UV_VERSION=0.11.19
set PY_VERSION=3.12.0
set TORCH_INDEX=https://download.pytorch.org/whl/cu126
set REQ=vla_training\requirements_joint.txt
set "PATH=%CD%\.uv;%PATH%"
set "UV_PYTHON_INSTALL_DIR=%CD%\.uv\python"
set "UV_CACHE_DIR=%CD%\.uv\cache"
rem slow networks: long timeouts, many retries; finished downloads stay in .uv\cache, so a rerun
rem after a network error only fetches what is still missing
set UV_HTTP_TIMEOUT=600
set UV_HTTP_RETRIES=10
set UV_CONCURRENT_DOWNLOADS=3
set PY=.venv\Scripts\python.exe

if exist .uv\uv.exe (
    for /f "tokens=2" %%v in ('.uv\uv.exe --version') do if not "%%v"=="%UV_VERSION%" del .uv\uv.exe
)
if not exist .uv\uv.exe (
    echo Getting uv %UV_VERSION% ...
    if not exist .uv mkdir .uv
    powershell -ExecutionPolicy ByPass -c "$env:UV_INSTALL_DIR='%CD%\.uv'; $env:UV_NO_MODIFY_PATH='1'; irm https://astral.sh/uv/%UV_VERSION%/install.ps1 | iex"
)

set CHECK=import platform, torch, torchvision, lerobot, transformers; assert platform.python_version()=='%PY_VERSION%'; assert torch.__version__.startswith('2.11.0+cu') and torchvision.__version__.startswith('0.26.0'); assert lerobot.__version__=='0.6.1' and transformers.__version__=='5.5.4'
if exist "%PY%" (
    "%PY%" -c "%CHECK%" 2>nul || (
        echo Rebuilding .venv - wrong or incomplete versions ...
        rmdir /s /q .venv
    )
)
if not exist "%PY%" (
    echo Installing Python %PY_VERSION%, PyTorch 2.11.0 CUDA 12.6 and LeRobot 0.6.1 - a few minutes the first time ...
    uv venv --python %PY_VERSION% --seed .venv || goto :problem
    uv pip install --python %PY% "torch==2.11.0" "torchvision==0.26.0" --index-url %TORCH_INDEX% || goto :problem
    uv pip install --python %PY% "lerobot[smolvla,dataset]==0.6.1" "transformers==5.5.4" -c %REQ% || goto :problem
    "%PY%" -c "%CHECK%" || goto :problem
)

"%PY%" -m vla_training.run_joint_training %*
echo.
pause
exit /b

:problem
echo PROBLEM: setting up .venv failed - see the messages above.
echo Network errors (timed out, connection reset): just run it again - what was already
echo downloaded is kept in .uv\cache and not fetched again.
pause
exit /b 1
