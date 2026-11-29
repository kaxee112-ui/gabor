@echo off
rem Napi döntéstámogató jelentés: friss hírek + árfolyam, majd megnyitja a böngészőben.
rem Első futáskor pár perc (hírtár feltöltése), utána naponta kb. 1-2 perc.
rem Kimenet: jelentesek\jelentes_<datum>.html es .txt
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
.venv\Scripts\python.exe -m tozsde.report --open
