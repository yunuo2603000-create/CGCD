@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "TABPFN_DISABLE_TELEMETRY=1"
"D:\DL\CGCD\python.exe" -u "%~dp0train_traffic.py" %*
exit /b %errorlevel%
