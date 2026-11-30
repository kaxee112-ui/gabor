@echo off
rem Tőzsde kereskedőpult a böngészőben. Az ablakot hagyd nyitva, amíg használod.
rem Első indításkor a becslés pár percig készül (hírek letöltése).
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
rem a felhőben (GitHub) készült becslések letöltése
git pull -q --ff-only
.venv\Scripts\python.exe -m tozsde.dashboard --open
pause
