@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0prokka-docker.ps1" %*
exit /b %ERRORLEVEL%
