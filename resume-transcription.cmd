@echo off
setlocal
cd /d "%~dp0"
if not exist ".local\logs" mkdir ".local\logs"
call sponsr.cmd resume >>".local\logs\queue.log" 2>&1
if errorlevel 1 (
    echo Check .local\logs\queue.log
    pause
    exit /b 1
)
