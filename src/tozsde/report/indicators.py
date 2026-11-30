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
