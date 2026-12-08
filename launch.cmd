@echo off
setlocal
cd /d "%~dp0"
set "JUPYTER_RUNTIME_DIR=%CD%\.work\.jupyter\runtime"
set "JUPYTER_DATA_DIR=%CD%\.work\.jupyter\data"
set "JUPYTER_CONFIG_DIR=%CD%\.work\.jupyter\config"
set "IPYTHONDIR=%CD%\.work\.ipython"
set "MPLCONFIGDIR=%CD%\.work\.matplotlib"
set "JUPYTERLAB_SETTINGS_DIR=%CD%\.work\.jupyter\lab-settings"
set "JUPYTERLAB_WORKSPACES_DIR=%CD%\.work\.jupyter\workspaces"
"%CD%\.venv\Scripts\python.exe" -m jupyterlab --ServerApp.ip=127.0.0.1 neural_compression.ipynb %*
if errorlevel 1 pause
