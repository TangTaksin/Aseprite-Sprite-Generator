@echo off
chcp 65001 >nul
setlocal
title Aseprite Sprite Generator
cd /d "%~dp0"

set "UV=%~dp0uv.exe"
if exist "%UV%" goto :sync
where uv >nul 2>&1
if not errorlevel 1 (
    set "UV=uv"
    goto :sync
)
if exist ".venv\Scripts\python.exe" goto :run
echo [ERROR] uv.exe is missing.
echo Download the ready-to-use zip from:
echo   https://github.com/TangTaksin/Aseprite-Sprite-Generator/releases
goto :failed

:sync
if not exist ".venv\Scripts\python.exe" (
    echo First run: downloading Python and libraries, about 3 GB. This happens only once.
    echo.
)
"%UV%" sync --frozen --no-dev
if not errorlevel 1 goto :run
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo [ERROR] Installation failed. Check your internet connection and free disk space, then run this file again.
    goto :failed
)
echo [WARNING] Could not update the libraries. Starting with the installed ones.

:run
".venv\Scripts\python.exe" launcher.py
if errorlevel 1 goto :failed
exit /b 0

:failed
echo.
pause
exit /b 1
