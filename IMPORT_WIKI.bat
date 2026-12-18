@echo off
setlocal
title Muse - make a lorebook from a fan wiki
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    python --version >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo.
    echo   This needs Python ^(free^), and it isn't installed yet.
    echo   Go to https://www.python.org/downloads/ , install it, and TICK "Add python.exe to PATH".
    echo.
    pause
    exit /b 1
)

%PY% tools\import_wiki.py %*
echo.
pause
