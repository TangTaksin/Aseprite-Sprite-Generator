@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

REM ===================================================================
REM Aseprite Sprite Generator - Modernized Setup and Run Script (Powered by uv)
REM ===================================================================

echo.
echo ========================================================
echo    Aseprite Sprite Generator [Powered by uv]
echo ========================================================
echo.

set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

echo Current directory: %SCRIPT_DIR%

REM [1/4] Check required files
echo [1/4] Checking required files...
if not exist "startup_script.py" (
    echo [ERROR] startup_script.py not found.
    pause
    exit /b 1
)

if not exist "sd_server.py" (
    if exist "paste.txt" (
        echo Found paste.txt - renaming to sd_server.py...
        move /y "paste.txt" "sd_server.py" >nul 2>&1
        echo [OK] Created sd_server.py
    ) else (
        echo [ERROR] sd_server.py not found.
        pause
        exit /b 1
    )
) else (
    echo [OK] sd_server.py found
)

REM [2/4] Check uv installation and Python 3.12 environment
echo [2/4] Checking environment manager...
where uv >nul 2>&1
if !errorlevel! equ 0 (
    echo [OK] uv detected
    set "USE_UV=1"
) else (
    echo [WARN] uv not found in PATH. Falling back to system python...
    set "USE_UV=0"
    python --version >nul 2>&1
    if !errorlevel! neq 0 (
        echo [ERROR] Neither uv nor system Python found in PATH.
        echo Please install uv or Python 3.10+
        pause
        exit /b 1
    )
)

REM [3/4] Virtual Environment Setup (.venv)
echo [3/4] Setting up virtual environment...
set "VENV_DIR=.venv"

if not exist "%VENV_DIR%\Scripts\activate.bat" (
    if "!USE_UV!"=="1" (
        echo [INFO] Creating .venv with Python 3.12 via uv...
        uv venv --seed --python 3.12 "%VENV_DIR%"
        if !errorlevel! neq 0 (
            echo [ERROR] Failed to create .venv with uv.
            pause
            exit /b 1
        )
    ) else (
        echo [INFO] Creating .venv with system python...
        python -m venv "%VENV_DIR%"
        if !errorlevel! neq 0 (
            echo [ERROR] Failed to create .venv.
            pause
            exit /b 1
        )
    )
    echo [OK] Virtual environment created successfully
) else (
    echo [OK] Virtual environment %VENV_DIR% ready
)

REM [4/4] Directories
echo [4/4] Checking directory structure...
if not exist "loras" mkdir loras
if not exist "models" mkdir models
if not exist "cache" mkdir cache
echo [OK] Directories ready

echo.
echo ========================================================
echo              Setup Complete! Starting Server...
echo ========================================================
echo.

call "%VENV_DIR%\Scripts\activate.bat"
if !errorlevel! neq 0 (
    echo [ERROR] Failed to activate venv.
    pause
    exit /b 1
)

echo [INFO] Running startup_script.py...
echo [INFO] First run will initialize model and dependencies.
echo.

python startup_script.py

echo.
echo ========================================================
echo                   Server Stopped
echo ========================================================
pause
exit /b 0
