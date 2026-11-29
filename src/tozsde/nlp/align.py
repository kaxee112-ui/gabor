"""Hírek időhelyes hozzárendelése az árfolyam-barokhoz.

EZ A RENDSZER LEGKRITIKUSABB PONTJA a look-ahead bias szempontjából.

Szabály: egy t időpontú döntéshez csak olyan hír használható, amelynek
    published_at + min_news_lag <= t
Ezt `pd.merge_asof(direction="backward")` biztosítja, soha nem sima
`merge`/`join` dátumra kerekítve (az a délutáni / zárás utáni hírt
"visszacsempészné" a nap reggelére).

Időzítés napi barnál (config: nlp.decision_time, alap 15:30 New York):
    * A t napi döntés időpontja: t nap 15:30 (de soha nem későbbi a bar
      zárásánál). Ekkor már csak a 15:29-ig (15:30 - 1 perc késleltetés)
      publikált hírek ismertek.
    * 15:30 után, zárás után, éjjel vagy hétvégén érkező hír a KÖVETKEZŐ
      kereskedési nap döntéséhez számít.
    * A backtest motor a t napi szignált t+1 nyitón hajtja végre
      (signal.shift(1)), így a hír és a kötés között mindig van idő.
"""
from __future__ import annotations

import pandas as pd

DEFAULT_DECISION_COL = "decision_time"


def _require_tz(ts: pd.Series | pd.DatetimeIndex, what: str) -> None:
    tz = ts.tz if isinstance(ts, pd.DatetimeIndex) else ts.dt.tz
    if tz is None:
        raise ValueError(f"{what}: időzóna nélküli időbélyeg. Csak tz-aware időt fogadunk el, "
                         "különben a hír és az árfolyam órája elcsúszhat.")


def add_decision_time(bars: pd.DataFrame, decision_time: str | None = "15:30",
                      exchange_timezone: str = "America/New_York",
                      col: str = DEFAULT_DECISION_COL) -> pd.DataFrame:
    """A `bars` másolata `col` oszloppal: mikor születik a döntés az adott barnál.

    `decision_time=None`: a döntés a bar zárásakor (időbélyegénél) születik.
    Egyébként a bar napja (tőzsdei zónában) + `decision_time`, de legfeljebb
    a bar időbélyege (a zárás utáni pillanatban hozott döntés nem lehet).
    """
    idx = pd.DatetimeIndex(bars.index)
    _require_tz(idx, "bars index")
    if decision_time is None:
        dt = idx
    else:
        local = idx.tz_convert(exchange_timezone).tz_localize(None)
        dt = (local.normalize() + pd.Timedelta(f"{decision_time}:00")) \
            .tz_localize(exchange_timezone).tz_convert(idx.tz)
        dt = dt.where(dt <= idx, idx)
    out = bars.copy()
    out[col] = dt
    return out


def _prepare(bars: pd.DataFrame, news_scores: pd.DataFrame, decision_col: str,
             value_col: str, min_news_lag: str | pd.Timedelta):
    if decision_col not in bars.columns:
        raise KeyError(f"A bars-ban nincs '{decision_col}' oszlop; használd az add_decision_time()-ot.")
    dec = bars[decision_col]
    _require_tz(dec, decision_col)
    if not dec.is_monotonic_increasing:
        raise ValueError(f"A '{decision_col}' oszlop nem időrendi.")
    lag = pd.Timedelta(min_news_lag)
    if lag < pd.Timedelta(0):
        raise ValueError("A min_news_lag nem lehet negatív (az jövőbe látás lenne).")

    news = news_scores[["published_at", value_col]].dropna()
    _require_tz(news["published_at"], "published_at")
    news = news.assign(available_at=(news["published_at"] + lag).dt.tz_convert(dec.dt.tz))
    return dec, news.sort_values("available_at", kind="stable").reset_index(drop=True), lag


def align_news_to_bars(bars: pd.DataFrame, news_scores: pd.DataFrame,
                       decision_col: str = DEFAULT_DECISION_COL,
                       min_news_lag: str = "1min",
                       value_col: str = "sentiment") -> pd.DataFrame:
    """Minden barhoz a döntés pillanatáig ismert LEGUTOLSÓ hír pontszáma.

    Paraméterek:
        bars: árfolyam DataFrame, `decision_col` oszloppal (tz-aware).
        news_scores: `published_at` és `value_col` oszlopokkal (tz-aware).
        min_news_lag: minimális késleltetés publikálás és felhasználás között.

    Visszaad: a `bars` másolata `value_col` és `news_published_at` oszloppal
    (NaN / NaT, ha még nem volt hír). Napi összesítéshez lásd daily_sentiment().
    """
    dec, news, _ = _prepare(bars, news_scores, decision_col, value_col, min_news_lag)
    left = pd.DataFrame({"_dec": dec.to_numpy(), "_pos": range(len(bars))})
    right = news.rename(columns={"published_at": "news_published_at"})
    m = pd.merge_asof(left, right, left_on="_dec", right_on="available_at",
                      direction="backward", allow_exact_matches=True)
    m = m.sort_values("_pos")
    out = bars.copy()
    out[value_col] = m[value_col].to_numpy()
    out["news_published_at"] = m["news_published_at"].to_numpy()
    if len(out):
        out["news_published_at"] = pd.to_datetime(out["news_published_at"], utc=True) \
            .dt.tz_convert(dec.dt.tz)
    return out


def daily_sentiment(bars: pd.DataFrame, news_scores: pd.DataFrame,
                    decision_col: str = DEFAULT_DECISION_COL,
                    min_news_lag: str = "1min", value_col: str = "sentiment",
                    ewm_halflife: float | None = 3.0,
                    coverage_start: pd.Timestamp | str | None = None) -> pd.DataFrame:
    """Barokénti hír-összesítés: az előző döntés óta (után) ismertté vált hírek.

    A t bar ablaka: (D[t-1], D[t]], ahol D a döntési idő, és egy hír akkor
    "ismert", ha published_at + min_news_lag <= D[t]. Az első bar ablaka egy
    munkanapnyi. A hétvégi / ünnepnapi hírek így a következő kereskedési napra
    esnek, semmi nem vész el és semmi nem számít kétszer.

    Megvalósítás: a hírek kumulált összegét és darabszámát `merge_asof(backward)`
    illeszti a döntési időkre, az ablakérték a két szomszédos döntés különbsége.

    Új oszlopok:
        news_count       hírek száma az ablakban (0 = nem volt hír)
        sentiment_mean   átlagos pontszám (NaN, ha nem volt hír)
        sentiment_ewm    exponenciálisan simított napi átlag (`ewm_halflife` bar
                         felezési idővel); hírtelen napon 0 felé halványul.
                         Csak múltbeli értékekből számol (kauzális).
    A `coverage_start` előtti barok (alapból: az első hír publikálása) minden
    oszlopa NaN: ott nincs hírlefedettség, ez nem "semleges hangulat".
    """
    dec, news, _ = _prepare(bars, news_scores, decision_col, value_col, min_news_lag)
    cum = pd.DataFrame({"available_at": news["available_at"],
                        "_n": range(1, len(news) + 1),
                        "_s": news[value_col].astype(float).cumsum().to_numpy()})
    # azonos időpontú hírek közül az utolsó kumulált érték számít
    cum = cum.drop_duplicates("available_at", keep="last")

    def cum_at(times: pd.Series) -> pd.DataFrame:
        left = pd.DataFrame({"_t": times.to_numpy()})
        m = pd.merge_asof(left, cum, left_on="_t", right_on="available_at",
                          direction="backward", allow_exact_matches=True)
        return m[["_n", "_s"]].fillna(0.0)

    at = cum_at(dec)
    n = at["_n"].diff()
    s = at["_s"].diff()
    if len(dec):
        first = cum_at(pd.Series([dec.iloc[0] - pd.offsets.BDay(1)]))
        n.iloc[0] = at["_n"].iloc[0] - first["_n"].iloc[0]
        s.iloc[0] = at["_s"].iloc[0] - first["_s"].iloc[0]

    if coverage_start is None and len(news):
        coverage_start = news["published_at"].min()
    if coverage_start is None:
        covered = pd.Series(False, index=range(len(dec)))
    else:
        cs = pd.Timestamp(coverage_start)
        cs = cs.tz_localize(dec.dt.tz) if cs.tzinfo is None else cs
        covered = pd.Series((dec >= cs).to_numpy())

    mean = s / n.where(n > 0)
    out = bars.copy()
    out["news_count"] = n.where(covered).to_numpy()
    out["sentiment_mean"] = mean.where(covered).to_numpy()
    if ewm_halflife:
        # a simítás a lefedettség kezdetétől indul; hírtelen napon 0 felé halványul
        ewm = mean[covered].fillna(0.0).ewm(halflife=ewm_halflife, adjust=False).mean()
        out["sentiment_ewm"] = ewm.reindex(range(len(dec))).to_numpy()
    return out
