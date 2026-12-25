@echo off
title DeepShield — AI Deepfake & Media Authenticity Detection System
cd /d "%~dp0\backend"
echo ============================================================
echo   Starting DeepShield Full-Stack Server
echo   Web App: http://localhost:5000
echo ============================================================
python app.py
pause
