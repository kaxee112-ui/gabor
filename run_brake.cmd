@echo off
rem Hangulat mint vészfék: VADER és FinBERT vs. mindig long (teljes időszak + walk-forward).
rem A letöltött hírek és a FinBERT-pontszámok a cache-ből jönnek (data_cache).
rem Kimenet: eredmenyek\6_veszfek.txt
cd /d "%~dp0"
if not exist eredmenyek mkdir eredmenyek
set PY=.venv\Scripts\python.exe
set PYTHONIOENCODING=utf-8
echo [%date% %time%] veszfek start > eredmenyek\allapot_veszfek.txt
%PY% -m tozsde.backtest.brake > eredmenyek\6_veszfek.txt 2>&1
echo [%date% %time%] veszfek kesz >> eredmenyek\allapot_veszfek.txt
