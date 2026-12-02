"""Egyszerű árfolyam-mutatók a napi jelentéshez (trend, volatilitás, stop-szintek).

Mind csak a legutolsó lezárt napig ismert adatból számol (a yfinance-provider
a le nem zárult bart eldobja). Szándékosan kevés és közismert mutató.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def _price(df: pd.DataFrame) -> pd.Series:
    """Osztalékkal korrigált záróár (ha van), a trendet ne torzítsa az osztalékfizetés."""
    return (df["adj_close"] if "adj_close" in df.columns else df["close"]).astype(float)


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Átlagos valódi napi ártartomány (Average True Range), egyszerű átlaggal."""
    prev = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(),
                    (df["low"] - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def price_indicators(df: pd.DataFrame, sma_short: int = 50, sma_long: int = 200,
                     vol_window: int = 21, vol_history: int = 252, atr_window: int = 14,
                     atr_mult: float = 2.0, stop_loss_pct: float | None = 0.05,
                     high_vol_ratio: float = 1.5, low_vol_ratio: float = 0.75,
                     periods_per_year: int = 252) -> dict[str, Any]:
    """Mutatók a `df` utolsó soráról (OHLC + adj_close, időrendben)."""
    p = _price(df)
    close = float(df["close"].iloc[-1])
    rets = p.pct_change(fill_method=None)
    out: dict[str, Any] = {"date": df.index[-1], "close": close}

    def chg(n: int) -> float:
        return float(p.iloc[-1] / p.iloc[-1 - n] - 1) if len(p) > n else math.nan

    out["chg_1d"], out["chg_1w"], out["chg_1m"] = chg(1), chg(5), chg(21)

    s_short = p.rolling(sma_short, min_periods=sma_short).mean().iloc[-1]
    s_long = p.rolling(sma_long, min_periods=sma_long).mean().iloc[-1]
    last = p.iloc[-1]
    out["above_sma_short"] = bool(last > s_short) if not np.isnan(s_short) else None
    out["above_sma_long"] = bool(last > s_long) if not np.isnan(s_long) else None
    if np.isnan(s_short) or np.isnan(s_long):
        out["trend"] = "kevés adat"
    elif last > s_short > s_long:
        out["trend"] = "emelkedő"
    elif last < s_short < s_long:
        out["trend"] = "csökkenő"
    else:
        out["trend"] = "oldalazó / vegyes"

    vol = rets.rolling(vol_window, min_periods=vol_window).std() * math.sqrt(periods_per_year)
    v_now = float(vol.iloc[-1]) if len(vol) else math.nan
    v_typ = float(vol.iloc[-vol_history:].median()) if vol.notna().any() else math.nan
    out["vol"], out["vol_typical"] = v_now, v_typ
    if math.isnan(v_now) or math.isnan(v_typ) or v_typ <= 0:
        out["vol_level"] = "kevés adat"
    elif v_now >= high_vol_ratio * v_typ:
        out["vol_level"] = "magas"
    elif v_now <= low_vol_ratio * v_typ:
        out["vol_level"] = "alacsony"
    else:
        out["vol_level"] = "szokásos"

    hi = p.iloc[-vol_history:].max()
    out["from_high"] = float(last / hi - 1)

    a = atr(df, atr_window).iloc[-1]
    out["atr"] = float(a) if not np.isnan(a) else math.nan
    out["stop_pct_level"] = close * (1 - stop_loss_pct) if stop_loss_pct else math.nan
    out["stop_atr_level"] = close - atr_mult * out["atr"] if not math.isnan(out["atr"]) else math.nan
    out["stop_atr_pct"] = atr_mult * out["atr"] / close if not math.isnan(out["atr"]) else math.nan
    return out


def breakout_frame(df: pd.DataFrame, window: int = 20, squeeze_lookback: int = 126,
                   squeeze_pct: float = 0.2, near_high: float = 0.03,
                   volume_mult: float = 1.5) -> pd.DataFrame:
    """Kitörés-gyanú minden napra, csak az adott napig ismert adatból.

    * szűk sáv: a Bollinger-szélesség (szórás / átlag, `window` nap) az elmúlt
      `squeeze_lookback` nap alsó `squeeze_pct` részében van;
    * csúcs közelében: a záróár legfeljebb `near_high`-val a megelőző `window`
      nap legmagasabb záróára (ellenállás) alatt, vagy már fölötte;
    * forgalom (csak megerősítés): a napi forgalom a `window` napos átlag
      `volume_mult`-szorosa fölött.
    Jel = szűk sáv ÉS csúcs közelében."""
    p = _price(df)
    width = p.rolling(window).std() / p.rolling(window).mean()
    rank = width.rolling(squeeze_lookback, min_periods=squeeze_lookback).rank(pct=True)
    res = p.shift(1).rolling(window).max()
    out = pd.DataFrame({"squeeze": rank <= squeeze_pct, "near": p >= res * (1 - near_high),
                        "res": res}, index=df.index)
    vol = df["volume"].astype(float) if "volume" in df.columns else pd.Series(np.nan, index=df.index)
    out["vol_up"] = vol >= volume_mult * vol.shift(1).rolling(window).mean()
    out["signal"] = out["squeeze"] & out["near"]
    return out


# Japán gyertyaalakzatok: név -> irány (+1 emelkedést, -1 esést "jósol" a szakirodalom)
CANDLES = {"hajnalcsillag": 1, "bikás bekebelezés": 1, "három fehér katona": 1, "bikás 3 vonalas csapás": 1,
           "esticsillag": -1, "medvés bekebelezés": -1, "három fekete varjú": -1, "medvés 3 vonalas csapás": -1,
           "kalapács": 1, "fordított kalapács": 1, "átszúró vonal": 1, "bikás marubozu": 1, "bikás harami": 1,
           "csipeszalj": 1, "szitakötő doji": 1, "emelkedő 3 módszer": 1, "EMA20/50 fel + ROC20": 1,
           "sírkő doji": -1, "eső 3 módszer": -1, "EMA20/50 le + ROC20": -1}


def candle_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Klasszikus gyertyaalakzatok minden napra (True, ha a nap záróbarja befejezi), csak
    az adott napig ismert adatból. Hosszú test: nagyobb a megelőző 20 nap átlagos testénél."""
    o, c = df["open"].astype(float), df["close"].astype(float)
    hi, lo = df["high"].astype(float), df["low"].astype(float)
    b = c - o
    rng = (hi - lo).where(hi > lo)
    upper, lower = hi - np.maximum(o, c), np.minimum(o, c) - lo
    ema20, ema50, roc20 = c.ewm(span=20).mean(), c.ewm(span=50).mean(), c.pct_change(20)
    long_ = b.abs() > b.abs().shift(1).rolling(20).mean()
    mid = (o + c) / 2
    sma = c.rolling(20).mean()
    down, up = (c < sma).shift(3, fill_value=False), (c > sma).shift(3, fill_value=False)
    s = lambda x, n: x.shift(n, fill_value=False) if x.dtype == bool else x.shift(n)  # noqa: E731
    bull, bear = b > 0, b < 0
    small2 = b.abs().shift(1) < 0.3 * b.abs().shift(2)
    out = {
        "hajnalcsillag": down & s(bear & long_, 2) & small2 & (s(np.maximum(o, c), 1) < s(c, 2))
        & bull & (c > s(mid, 2)),
        "esticsillag": up & s(bull & long_, 2) & small2 & (s(np.minimum(o, c), 1) > s(c, 2))
        & bear & (c < s(mid, 2)),
        "bikás bekebelezés": down & s(bear, 1) & bull & (o <= s(c, 1)) & (c >= s(o, 1)),
        "medvés bekebelezés": up & s(bull, 1) & bear & (o >= s(c, 1)) & (c <= s(o, 1)),
        "három fehér katona": s(down, 2) & (bull & long_ & (c > s(c, 1)) & (o > s(o, 1)) & (o < s(c, 1)))
        .astype(int).rolling(3).sum().eq(3),
        "három fekete varjú": s(up, 2) & (bear & long_ & (c < s(c, 1)) & (o < s(o, 1)) & (o > s(c, 1)))
        .astype(int).rolling(3).sum().eq(3),
        # három azonos irányú gyertya, majd egy ellentétes, amely mindhármat átfogja
        "bikás 3 vonalas csapás": s(bear & (c < s(c, 1)), 1).astype(int).rolling(3).sum().eq(3) & bull
        & (o <= s(c, 1)) & (c >= s(o, 3)),
        "medvés 3 vonalas csapás": s(bull & (c > s(c, 1)), 1).astype(int).rolling(3).sum().eq(3) & bear
        & (o >= s(c, 1)) & (c <= s(o, 3)),
        "kalapács": down & (b.abs() <= 0.3 * rng) & (lower >= 0.6 * rng),
        "fordított kalapács": down & (b.abs() <= 0.3 * rng) & (upper >= 0.6 * rng),
        "átszúró vonal": down & s(bear & long_, 1) & (o < s(c, 1)) & (c > s(mid, 1)) & (c < s(o, 1)),
        "bikás marubozu": bull & long_ & (b >= 0.95 * rng),
        "bikás harami": down & s(bear & long_, 1) & bull & (o > s(c, 1)) & (c < s(o, 1)),
        "csipeszalj": down & s(bear, 1) & bull & ((lo - s(lo, 1)).abs() <= 0.002 * c),
        "szitakötő doji": down & (b.abs() <= 0.1 * rng) & (lower >= 0.7 * rng),
        "sírkő doji": up & (b.abs() <= 0.1 * rng) & (upper >= 0.7 * rng),
        # hosszú gyertya, 3 kicsi a tartományán belül, majd újabb hosszú ugyanarra
        "emelkedő 3 módszer": s(bull & long_, 4) & (hi.rolling(3).max().shift(1) <= s(hi, 4))
        & (lo.rolling(3).min().shift(1) >= s(lo, 4)) & bull & (c > s(c, 4)),
        "eső 3 módszer": s(bear & long_, 4) & (hi.rolling(3).max().shift(1) <= s(hi, 4))
        & (lo.rolling(3).min().shift(1) >= s(lo, 4)) & bear & (c < s(c, 4)),
        "EMA20/50 fel + ROC20": (ema20 > ema50) & s(ema20 <= ema50, 1) & (roc20 > 0),
        "EMA20/50 le + ROC20": (ema20 < ema50) & s(ema20 >= ema50, 1) & (roc20 < 0),
    }
    return pd.DataFrame({k: v.fillna(False).astype(bool) for k, v in out.items()}, index=df.index)
