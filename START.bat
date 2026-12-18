@echo off
setlocal
title Muse - your roleplay AI for Janitor AI
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    python --version >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo.
    echo   Muse needs Python ^(free^), and it isn't installed yet.
    echo.
    echo   1. Go to https://www.python.org/downloads/ and click the yellow Download button.
    echo   2. Run the installer. At the bottom, TICK "Add python.exe to PATH".
    echo   3. Double-click START.bat again.
    echo.
    pause
    exit /b 1
)

%PY% start.py %*
if errorlevel 1 (
    echo.
    echo   Muse stopped with a problem. The message above says what happened.
    pause
)
