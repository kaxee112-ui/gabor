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
│   ├── nlp/                  # VADER / FinBERT hangulat, napi illesztés (merge_asof) ✅ kész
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

## Hír-hangulat (NLP)

```bash
python -m tozsde.nlp                    # VADER (gyors), a config tickereire
pip install -e ".[finbert]"             # egyszer, ha FinBERT-et is szeretnél (~1-2 GB)
python -m tozsde.nlp --model finbert    # pontosabb, CPU-n lassabb; első futáskor letölti a modellt
```

Tickerenként a `data_cache/sentiment_daily_<TICKER>_<modell>.csv` fájlba írja a napi táblát,
és kiírja az utolsó napokat. Oszlopok:

* `news_count`: hány hír vált ismertté az előző döntés óta (0 = nem volt hír);
* `sentiment_mean`: ezek átlagos hangulata, -1 (negatív) ... +1 (pozitív); hír nélkül üres;
* `sentiment_ewm`: simított hangulat (felezési idő `nlp.ewm_halflife` nap), hír nélkül 0 felé halványul.
* `sentiment_reliable`: használható-e aznap a hangulat. Hamis, ha nem volt hír, ha a hírszám
  gyanúsan kevés (`news_low`: az előző 20 nap mediánjának negyede alatt), vagy ha egy naptári
  napon 200+ hír jött, amit a forrás levághatott (`news_capped`). Beállítás: `nlp.quality`.
  A parancssor havi hírlefedettséget is kiír, így egy kimaradt hónap azonnal látszik.

Look-ahead védelem (`nlp/align.py`):

* A t napi döntés **15:30**-kor születik (`nlp.decision_time`). Ekkor csak a legalább 1 perccel
  korábban publikált hír ismert (`nlp.min_news_lag`).
* A 15:30 utáni, zárás utáni, éjszakai, hétvégi és ünnepnapi hír a **következő kereskedési nap**
  döntéséhez számít. A motor ezt a szignált t+1 nyitón hajtja végre.
* Az illesztés `pd.merge_asof(direction="backward")`, soha nem dátumra kerekített `merge`.
  A teszt azt is ellenőrzi, hogy egy később érkező hír a korábbi napok értékét nem változtatja meg.
* A hírlefedettség kezdete előtti napokon (a Finnhub kb. 1 évet ad) az oszlopok üresek: az nem
  „semleges hangulat”, hanem hiányzó adat.

Modellek: a **VADER** általános szótár, ezért kapott egy rövid pénzügyi kiegészítést (upgrade,
downgrade, miss, beat...; `nlp.vader.finance_lexicon`). A **FinBERT** pénzügyi hírekre tanított,
pontszáma P(pozitív) - P(negatív). Minden hír pontszáma cache-be kerül (`data_cache/sentiment_*.pkl`),
így egy hírt csak egyszer kell pontozni.

## Ütemterv

1. ✅ Alap fájlstruktúra
2. ✅ Adatgyűjtő modul (yfinance árfolyam, Finnhub / Alpha Vantage hírek, cache)
3. ✅ NLP modul (VADER, FinBERT) + look-ahead tesztek
4. Backtest motor (portfólió + kockázatkezelés beillesztve)
5. Walk-forward értékelés és riport
