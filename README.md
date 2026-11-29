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
│   ├── backtest/             # motor, hangulat-stratégia, költségek, CLI        ✅ kész
│   ├── metrics/              # Sharpe, Sortino, Max Drawdown, Profit Factor  ✅ kész
│   ├── validation/           # walk-forward / TimeSeriesSplit értékelés, CLI   ✅ kész
│   └── report/               # napi döntéstámogató jelentés (HTML + szöveg)  ✅ kész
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

FinBERT telepítése Windowson, csak CPU-s torch-csal (kisebb, nem kell videokártya):

```bash
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -e ".[finbert]"
```

* Az első FinBERT-futás minden hírt pontoz (kb. 1 év, 2 ticker, ~40 ezer hír: CPU-n
  akár fél-egy óra). 1000 hírenként ment és kiírja, mennyi van még hátra; megszakítás
  után onnan folytatja. A következő futások már a cache-ből olvasnak.
* Összevetés: `python -m tozsde.backtest --model finbert` és
  `python -m tozsde.validation --model finbert`, ugyanazokkal a szabályokkal, mint VADER-rel.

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

## Backtest

```bash
python -m tozsde.backtest                  # hír-hangulat stratégia vs. "mindig long"
python -m tozsde.backtest --tickers AAPL   # csak egy ticker
python -m tozsde.backtest --model finbert  # FinBERT-hangulattal
```

Kiírja a két stratégia mutatóit egymás mellett (nettó és költség előtti hozam, CAGR, **Sharpe,
Sortino, Max Drawdown, Profit Factor**, kitettség, éves költség, kötésszám, nyerő arány, stopok),
a legutóbbi jelzést tickerenként (több tickernél tickerenkénti bontást is: minden részvény külön
futtatva, `data_cache/backtest_per_ticker_<modell>.csv`, és hogy hány tickeren jobb a hangulat Sharpe-ja), és a `data_cache/backtest_equity_<modell>.csv` / `backtest_trades_<modell>.csv`
fájlokba menti a tőkegörbét és a kötéseket. Az értékelési időszak az, amikortól minden tickernek
van hírlefedettsége (kb. 1 év); az ár előtte `backtest.warmup_days` napig csak bemelegítés.
A rövid tőzsdei múltú papírok (pl. a 2026 júniusában bevezetett SPCX) ebből kimaradnak
(`backtest.min_history_days`), különben a közös időszak az ő pár hónapjukra zsugorodna.

**Tickerek**: a config `data.tickers` listája az 50 legnagyobb amerikai cég (2026. november) +
RBLX. A `data.own_tickers` Gábor saját részvényei („saját” címke): TSLA, SPCX, RBLX, NVDA.
Teljes futás: `run_multi.cmd` (letöltés + VADER), FinBERT-tel: `run_multi.cmd finbert`.
Az első hírletöltés 51 tickerre a Finnhub ingyenes kerete (60 lekérés/perc) miatt több óra,
utána a cache-ből megy.

**Stratégia** (`strategy` a configban, szándékosan kevés paraméter): a `sentiment_ewm` 60 napos
z-pontszáma > 0,5 → long, < 0 → kilép. Megbízhatatlan hírnapon (kevesebb mint 20 hír, a szokásos
hírszám fele alatt, vagy `sentiment_reliable` hamis) nem cselekszik, az előző állapotot tartja;
így a 2026. aug. 11–31-i Finnhub-hiány nem ad hamis jelet.

**Motor** (`backtest/engine.py`), naponként:

1. a tegnapi jel alapján számolt célsúly teljesítése **a mai nyitón** (soha nem ugyanazon a baron),
   jutalék + fél spread + slippage költséggel mindkét oldalon;
2. stop-loss / take-profit napközben, konzervatívan (gapnél a nyitón; ha mindkettő teljesülhetett,
   a stop); stop után `risk.stop_reentry_bars` napig nincs visszalépés;
3. értékelés záróáron;
4. drawdown-vészfék: `risk.max_drawdown_stop` visszaesésnél minden zár, `cooldown_bars` nap szünet;
5. célsúly a holnapi nyitóra: irány × súly (egyenlő / inverz vol) × vol-target, max.
   `max_position_weight` eszközönként és `max_gross_exposure` összesen. A méret igazítása csak
   `portfolio.rebalance` napokon (alapból hetente), irányváltás mindig azonnal.

A teszt azt is ellenőrzi, hogy a jövőbeli árak és hangulat megváltoztatása a korábbi napok
eredményét nem módosítja. A "mindig long" ugyanazokkal a szabályokkal fut, így a különbség
a hangulatjel hozzáadott értéke. Egyetlen időszak nem bizonyíték: a walk-forward értékelés a
következő lépés.

## Walk-forward értékelés

```bash
python -m tozsde.validation                  # config tickerei és beállításai
python -m tozsde.validation --tickers AAPL
```

Az egy backtestnél szigorúbb próba. Az időt szakaszokra bontja (`validation`: alapból 120 nap
tanuló + 1 nap kihagyás + 40 nap teszt, bővülő tanuló ablakkal; vagy `method: timeseries_split`).
Minden szakaszban:

1. a kis paraméterrács (`validation.param_grid`, alapból `entry_z` × `lookback` = 6 kombináció)
   minden pontját lefuttatja **csak a tanuló szakasz végéig levágott adaton**, és a költségek
   utáni Sharpe szerint legjobbat választja (holtversenynél a config alapértékét);
2. ezzel a paraméterrel fut a következő, még nem látott teszt szakaszon.

A végeredmény az összefűzött teszt szakaszoké (out-of-sample), a "mindig long"-gal összevetve.
Kiírja szakaszonként a választott paramétert, a tanuló és a teszt Sharpe-ot (ha a teszt sokkal
rosszabb, az overfitting jele), és hogy hány szakaszban verte a viszonyítási alapot. Kimenet:
`data_cache/walkforward_folds_<modell>.csv`, `walkforward_oos_returns_<modell>.csv` (modell = vader / finbert). A teszt azt is ellenőrzi,
hogy a tanuló futások soha nem látják a teszt szakasz adatát.

Kb. 1 év hírből csak 3 szakasz fér ki: ez kevés a biztos következtetéshez.

## Hangulat mint vészfék

```bash
python -m tozsde.backtest.brake                  # VADER és FinBERT, a config tickerei
python -m tozsde.backtest.brake --models vader   # csak VADER
```

Windows-on egyszerűbb: dupla katt a `run_brake.cmd`-re (kimenet: `eredmenyek\6_veszfek.txt`).

Az alap a "mindig long" (ugyanazokkal a súly-, stop- és DD-szabályokkal); a hangulat vételt nem
ad, csak **fékez**: ha a ticker hangulatának z-pontszáma `-brake.brake_z` alá esik (szokatlanul
negatív hírek), a pozíció a teljes méret `brake.scale`-szerese lesz (0 = lezár, 0.5 = felére),
és ha a z újra `brake.release_z` fölé megy, visszaáll. Kevés hírű (megbízhatatlan) napon a fék
állapota nem változik. A t napi jel a t+1 nyitón teljesül, költséggel.

Három összevetés modellenként: (1) teljes időszak alapparaméterekkel; (2) **azonos kitettségű
long**: mindig long állandó, a fékes változat átlagos méretével. Ha ez ugyanolyan jó, a kisebb
visszaesés csak a kisebb pozícióból jön, nem a hírekből; (3) walk-forward, ahol a fék küszöbét és
mértékét (`brake.param_grid`, 3 × 2) csak a tanuló szakaszon választja, Sortino szerint.
Kimenet: `data_cache/brake_equity.csv`, `brake_per_ticker.csv`, `brake_walkforward_folds_<modell>.csv`.

## Napi döntéstámogató jelentés

```bash
python -m tozsde.report            # a config összes részvényére, VADER-rel
python -m tozsde.report --open     # utána megnyitja a böngészőben
```

Windows-on elég duplán kattintani a `napi_jelentes.cmd` fájlra. A kimenet a
`jelentesek/jelentes_<dátum>.html` (és `.txt`). Részvényenként:

* **Hírhangulat** a legutolsó kereskedési napon: a részvény saját elmúlt 60 napjához
  mérve (z-érték), az 5 nappal korábbihoz képesti változással, a hírszámmal és azzal,
  hogy megbízható-e (kevés hírnél nem az).
* **Friss hírek**: az utolsó nap 15:30-a (New York) óta, reggel ezek az éjszakai hírek,
  a legpozitívabb és legnegatívabb címekkel.
* **Trend** (50 és 200 napos átlag), **volatilitás** a szokásoshoz képest, távolság az
  egyéves csúcstól, **stop-szintek** (a config 5%-os stopja és 2×ATR).
* **Figyelendő** pontok, és ha van, a backtest tickerenkénti eredménye.
* A saját részvények (`data.own_tickers`) „saját” címkével, a lista elején.

**Ez nem vételi / eladási jelzés.** A backtest szerint a hangulat önmagában nem adott
előnyt a mindig tartott portfólióhoz képest; ezt a jelentés teteje is kiírja
(`report.backtest_note`, új backtest után frissítendő).

A hírek növekményesen töltődnek (`data_cache/news_store_*.pkl`): naponta csak az új
napok jönnek le, az első futás a korábbi teljes letöltésekből indul. Look-ahead nincs:
árfolyam csak a lezárt napig, a hangulat ugyanazzal a 15:30-as döntési idővel, mint a
backtestben. Beállítások: `report:` a `config/settings.yaml`-ban. Automatikus reggeli
futás (pl. Windows Feladatütemező) nincs beállítva.

## Ütemterv

1. ✅ Alap fájlstruktúra
2. ✅ Adatgyűjtő modul (yfinance árfolyam, Finnhub / Alpha Vantage hírek, cache)
3. ✅ NLP modul (VADER, FinBERT) + look-ahead tesztek
4. ✅ Backtest motor (portfólió + kockázatkezelés beillesztve)
5. ✅ Walk-forward értékelés és riport
6. ✅ Hangulat mint vészfék (`python -m tozsde.backtest.brake`)
