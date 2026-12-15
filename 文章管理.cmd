@echo off
cd /d "%~dp0"
node manager.js
if errorlevel 1 pause
