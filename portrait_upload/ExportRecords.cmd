@echo off
cd /d "%~dp0"
runtime\python.exe server.py --export
pause
