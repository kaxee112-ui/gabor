# Tőzsde – rövid eligazítás

Python döntéstámogató eszköz (nem kereskedőrobot): árfolyam (yfinance) + Finnhub hírek
VADER-hangulattal, backtest, napi HTML jelentés és böngészős kereskedőpult.
A tulajdonos nem fejlesztő, magyarul kommunikálunk; minden szöveg a felületen magyar.

## Hol mi van (src/tozsde/)
- `data/`: yfinance ár, Finnhub hírek (`finnhub.py`), növekményes hírtár (`news_store.py`), pickle cache (`data_cache/`).
- `nlp/`: VADER pontozás (+ pénzügyi szótár), napi illesztés `merge_asof`-fal (`align.py`), hírminőség (`quality.py`).
- `backtest/`: motor (t napi jel → t+1 nyitó), stratégiák, vészfék (`brake.py`). `validation/`: walk-forward.
- `report/`: napi jelentés (`python -m tozsde.report`). `dashboard/`: kereskedőpult, 127.0.0.1:8765, csak stdlib szerver + `static/index.html`, ikon: `static/ikon.ico`.
  A CIB-es Eurizon BUX-alap doboza: `dashboard/fund.py` (BAMOSZ árfolyam), beállítás: `dashboard.fund`.
- Minden paraméter: `config/settings.yaml`. Saját részvények: `data.own_tickers` („saját” címke);
  a pultban szerkesztett lista (`data_cache/sajat_reszvenyek.json`) a gépen felülírja, a felhős becslés a configot látja.
  Vételek (nap, ár, darab): `data_cache/sajat_vetelek.json`, magánadat, csak a gépen.

## Futtatás
- Tesztek: `pytest` (hálózat nélkül futnak). Felhőben az NLTK letöltéshez `NLTK_ALLOW_PROXIED_URLOPEN=1` kell.
- A felhőből a Yahoo és a Hugging Face nem érhető el: élő futás csak a tulajdonos Windows gépén.
- Indítók a gépen (dupla kattintás): `felulet.cmd` (a napi jelentés is innen nyílik), `run_multi.cmd`, `run_brake.cmd`.
  A `.cmd` fájlok CRLF sorvégűek (`.gitattributes`).
- Windowson a pip csak így megy: `.venv\Scripts\python.exe -m pip ...`

## Szabályok
- Minimális kód: nincs felesleges absztrakció, boilerplate, „jövőbiztos” réteg.
- Look-ahead tilos: pontos időbélyegek, `shift(1)` / `merge_asof(direction="backward")`.
- Költség, spread, slippage mindig benne; mutatók: Sharpe, Sortino, Max Drawdown, Profit Factor.
- A `.env`-et soha ne nyisd meg és ne commitold.
- A becslés és a jelentés tájékoztató. A „vétel ajánlott / eladás ajánlott / tartás” jelzés
  (Gábor kérése, 2026-12) mellett mindig maradjon kint, hogy nem garancia, és az eddigi beválás.
- Becslés: az első mentés marad; kivétel: nyitás előtti mozgás nélkülit nyitás előtt leváltja az azt látó.
- Tőzsdei ünnepnapok: `dashboard/estimates.py` `HOLIDAYS`, évente bővíteni (most 2027 végéig).

## Eddigi eredmény
A hírhangulat 49 részvényen, költségekkel nem verte a tartást (1 év: +0,7% vs +9,2%;
walk-forward: −0,2% vs +3,0%). A FinBERT sem hozott előnyt, ezért kikerült.
