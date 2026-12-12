@echo off
rem Operatör ekranını açar: çift tıklayın. Bu pencere açık kaldıkça ekran çalışır; kapatınca durur.
chcp 65001 >nul
title Gogus BT siniflandirma
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python ortami bulunamadi. Once proje klasorunde su iki komutu bir kez calistirin:
  echo     python -m venv .venv
  echo     .venv\Scripts\pip install -r requirements.txt
  pause
  exit /b 1
)
".venv\Scripts\python.exe" sunucu.py
if errorlevel 1 pause
