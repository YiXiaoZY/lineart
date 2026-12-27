@echo off
cd /d "%~dp0"
if exist "runtime\python.exe" (
  runtime\python.exe check_uploads.py
) else (
  python check_uploads.py
)
pause
