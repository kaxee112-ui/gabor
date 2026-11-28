"""Hírlefedettség-ellenőrzés: hiányos vagy csonkolt napok jelzése.

Miért kell: ha egy napra a forrás a hírek egy részét nem adta le (kimaradt
időszak, API találatkorlát), akkor az átlag pár véletlen hírből jön, ami
torzítja a jelet. Ezt nem javítjuk ki (kitalált adattal nem lehet), hanem
megjelöljük, hogy a stratégia az ilyen napokon ne támaszkodjon a hangulatra.

Look-ahead védelem: a "szokásos" hírszám csak a MÚLTBÓL számol
(gördülő medián, shift(1)), így a t nap jelzése nem függ későbbi napoktól.

Jelzések (daily_sentiment kimenetére):
    news_baseline      az előző `window` lefedett nap hírszám-mediánja
    news_low           news_count < low_ratio * news_baseline (gyanúsan kevés)
    news_capped        news_count >= cap_count (lehet, hogy a forrás levágta)
    sentiment_reliable a hangulat használható: van lefedettség, van hír,
                       és se nem gyanúsan kevés, se nem csonkolt
"""
from __future__ import annotations

import pandas as pd

from .align import DEFAULT_DECISION_COL, daily_sentiment


def capped_days(news: pd.DataFrame, cap_count: int) -> pd.Index:
    """Naptári napok (a hírek időzónájában), amikor a hírszám elérte a `cap_count`-ot."""
    if news.empty:
        return pd.Index([])
    day = news["published_at"].dt.tz_localize(None).dt.normalize()
    vc = day.value_counts()
    return vc.index[vc >= cap_count]


def flag_news_quality(daily: pd.DataFrame, news: pd.DataFrame | None = None,
                      window: int = 20, min_periods: int = 5, low_ratio: float = 0.25,
                      cap_count: int | None = 200, decision_col: str = DEFAULT_DECISION_COL,
                      min_news_lag: str = "1min") -> pd.DataFrame:
    """Jelzőoszlopok a daily_sentiment() kimenetéhez (lásd a modul leírását).

    A csonkolás-gyanút NAPTÁRI naponként nézzük a nyers `news`-on (a hétfői
    ablak a hétvégét is tartalmazza, az önmagában nem gyanús), és az a bar
    kap jelzést, amelynek ablakába a gyanús nap hírei esnek.
    """
    if "news_count" not in daily.columns:
        raise KeyError("Hiányzik a news_count oszlop; előbb daily_sentiment() kell.")
    out = daily.copy()
    n = out["news_count"]
    covered = n.notna()
    base = (n[covered].rolling(window, min_periods=min_periods).median().shift(1)
            .reindex(out.index))
    out["news_baseline"] = base
    out["news_low"] = covered & base.notna() & (n < low_ratio * base)
    out["news_capped"] = False
    if cap_count and news is not None and len(news):
        bad = capped_days(news, cap_count)
        day = news["published_at"].dt.tz_localize(None).dt.normalize()
        ind = news.assign(_cap=day.isin(bad).astype(float).to_numpy())
        hit = daily_sentiment(daily, ind, decision_col=decision_col, min_news_lag=min_news_lag,
                              value_col="_cap", ewm_halflife=None,
                              coverage_start=news["published_at"].min())["sentiment_mean"]
        out["news_capped"] = covered & (hit.fillna(0) > 0)
    out["sentiment_reliable"] = (covered & (n > 0) & ~out["news_low"] & ~out["news_capped"])
    return out


def news_coverage_report(news: pd.DataFrame, freq: str = "M",
                         cap_count: int | None = 200) -> pd.DataFrame:
    """Havi (vagy `freq` szerinti) összesítő a nyers hírekről: hírszám, napi
    átlag, és hány napon érte el a hírszám a `cap_count`-ot (csonkolás gyanú).
    A hónapon belüli hirtelen visszaesés (pl. júliusi 2000 után augusztusi 700)
    itt azonnal látszik."""
    if news.empty:
        return pd.DataFrame(columns=["news", "days_with_news", "per_day", "capped_days"])
    ts = news["published_at"]
    day = ts.dt.tz_localize(None).dt.normalize()
    per_day = day.value_counts().sort_index()
    period = {"M": "M", "W": "W"}.get(freq, freq)
    g = per_day.groupby(per_day.index.to_period(period))
    rep = pd.DataFrame({
        "news": g.sum(),
        "days_with_news": g.size(),
    })
    rep["per_day"] = (rep["news"] / rep["days_with_news"]).round(1)
    rep["capped_days"] = g.apply(lambda s: int((s >= cap_count).sum())) if cap_count else 0
    rep.index.name = "period"
    return rep
