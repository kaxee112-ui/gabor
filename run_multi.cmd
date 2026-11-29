@echo off
rem Teljes futás a config összes tickerére: hírletöltés, VADER backtest + walk-forward.
rem FinBERT csak kérésre (sok tickernél órákig fut): run_multi.cmd finbert
rem Megszakítás után újraindítható: a letöltött hírek és a pontozás a cache-ből folytatódik.
rem Kimenet: eredmenyek\*.txt
cd /d "%~dp0"
if not exist eredmenyek mkdir eredmenyek
set PY=.venv\Scripts\python.exe
set PYTHONIOENCODING=utf-8
echo [%date% %time%] start > eredmenyek\allapot.txt
%PY% -m tozsde.data > eredmenyek\1_letoltes.txt 2>&1
echo [%date% %time%] letoltes kesz >> eredmenyek\allapot.txt
%PY% -m tozsde.backtest > eredmenyek\2_backtest_vader.txt 2>&1
%PY% -m tozsde.validation > eredmenyek\3_walkforward_vader.txt 2>&1
echo [%date% %time%] vader kesz >> eredmenyek\allapot.txt
if /i not "%1"=="finbert" goto :eof
%PY% -m tozsde.backtest --model finbert > eredmenyek\4_backtest_finbert.txt 2>&1
%PY% -m tozsde.validation --model finbert > eredmenyek\5_walkforward_finbert.txt 2>&1
echo [%date% %time%] finbert kesz >> eredmenyek\allapot.txt
