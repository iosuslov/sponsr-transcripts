@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Please follow the setup instructions in README.md.
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -u -m sponsr_transcripts %*
exit /b %errorlevel%
