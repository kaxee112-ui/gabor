# Tőzsde – elemző, hír-sentiment és backtesting rendszer

> **Döntéstámogató eszköz, nem kereskedőrobot.** A visszatesztelt eredmény nem
> garancia a jövőbeli teljesítményre. Éles döntés előtt mindig nézd meg a
> költségek utáni, out-of-sample számokat.

## Felépítés

```
tozsde/
├── config/settings.yaml      # minden paraméter (tickerek, költségek, validáció)
├── .env.example              # API kulcsok helye (FINNHUB_API_KEY, ALPHAVANTAGE_API_KEY)
├── src/tozsde/
│   ├── config.py             # konfiguráció és titkok betöltése
│   ├── data/                 # yfinance árfolyam, Finnhub / AV hírek, cache   ✅ kész
│   ├── nlp/                  # SentimentModel + align_news_to_bars (merge_asof)
│   ├── portfolio/            # egyenlő / inverz vol súly, vol-target méretezés ✅ kész
│   ├── risk/                 # stop-loss, take-profit, limitek, DD-vészfék   ✅ kész
│   ├── backtest/             # Strategy, run_backtest, CostModel
│   ├── metrics/              # Sharpe, Sortino, Max Drawdown, Profit Factor  ✅ kész
│   └── validation/           # walk-forward felosztás                         ✅ kész
├── tests/                    # pytest
├── notebooks/                # feltáró elemzés (nem termelési kód)
└── data_cache/               # letöltött adatok (gitignore)
```

## Alapelvek a kódban

| Elv | Hol érvényesül |
|---|---|
| Moduláris architektúra | `data` → `nlp` → `backtest` → `metrics`, interfészeken (ABC) keresztül |
| Look-ahead bias tilos | hír ↔ bar illesztés csak `merge_asof(direction="backward")` + `min_news_lag`; a motor `signal.shift(1)`-gyel hajt végre t+1-en |
| Kockázati mutatók | `metrics.summary()` mindig Sharpe, Sortino, MDD, Profit Factor |
| Overfitting ellen | `validation.walk_forward_splits`, `gap`, kevés paraméteres stratégiák |
| Portfólió és kockázat | súlyok és vol-becslés `shift(1)`-gyel; stop konzervatívan: gapnél nyitó áron, ha stop és TP egy barban, a stop győz |
| Valósághű költségek | `CostModel`: jutalék + fél spread + slippage, nem nulla alapértékek |

## Telepítés

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"          # FinBERT-hez: pip install -e ".[dev,finbert]"
cp .env.example .env             # és írd be a Finnhub kulcsot
pytest
```

## Adatletöltés (élő)

```bash
python -m tozsde.data --no-news     # csak árfolyam (yfinance)
python -m tozsde.data               # árfolyam + hírek (alapból Finnhub)
```

```python
from tozsde.config import load_config
from tozsde.data import price_provider_from_config, news_provider_from_config

cfg = load_config()
prices = price_provider_from_config(cfg).get_prices("AAPL", "2024-01-01")
news = news_provider_from_config(cfg).get_news("AAPL", "2024-01-01")
```

* A napi bar időbélyege a **zárás** (16:00 New York), a le nem zárult bar eldobva.
* A hír `published_at`-je a tényleges publikálási idő, tz-aware.
* **Hírforrás** (`data.news.provider`):
  * `finnhub` (alapértelmezett): ingyenes kulccsal megy, kb. 1 év múlt, 60 lekérés/perc,
    az időbélyeg egyértelmű UTC Unix idő. Kulcs: https://finnhub.io/register → `FINNHUB_API_KEY`.
  * `alphavantage`: a NEWS_SENTIMENT 2026 óta csak **prémium** kulccsal ad hírt; az ingyenes
    kulcs "premium endpoint" választ kap (`PremiumEndpointError`).
* Minden letöltés a `data_cache/`-be kerül. Lezárt időszak soha nem töltődik le
  újra, nyitott időszak 12 h (ár) / 24 h (hír) után. Hibás vagy kvótaüzenetes válasz nem kerül cache-be.
* A parancssori letöltőben egy ticker hibája nem állítja le a többit; kvóta- vagy
  jogosultsági hibánál az adott forrásból nem kér tovább (úgyis ugyanaz jönne).

## Ütemterv

1. ✅ Alap fájlstruktúra
2. ✅ Adatgyűjtő modul (yfinance árfolyam, Alpha Vantage hírek, cache)
3. NLP modul (VADER, majd FinBERT) + look-ahead tesztek
4. Backtest motor (portfólió + kockázatkezelés beillesztve)
5. Walk-forward értékelés és riport
