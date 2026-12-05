@echo off
rem One-click runner. Try python, then the py launcher.
setlocal
cd /d "%~dp0"
python agent.py %*
if errorlevel 9009 py -3 agent.py %*
