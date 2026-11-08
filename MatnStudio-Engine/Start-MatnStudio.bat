@echo off
title MatnStudio — Commercial Urdu Nastaleeq OCR Suite
cd /d "%~dp0"
echo ========================================================
echo   Launching MatnStudio Urdu Document Suite...
echo ========================================================
start http://127.0.0.1:5000
python webapp.py
pause

