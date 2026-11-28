"""Pozícióméretezés volatilitás-célzással."""
from __future__ import annotations

import numpy as np
import pandas as pd


def volatility_target_scale(returns: pd.Series, target_vol: float = 0.15,
                            lookback: int = 21, max_leverage: float = 1.0,
                            periods_per_year: int = 252) -> pd.Series:
    """Szorzó, amivel a pozíciót skálázva az évesített volatilitás ~ target_vol.

    A becslés t-1-ig ismert adatból készül (`shift(1)`), és `max_leverage`-dzsel
    felülről korlátos (alapból 1.0 = nincs tőkeáttétel).
    """
    vol = returns.rolling(lookback, min_periods=lookback).std().shift(1) * np.sqrt(periods_per_year)
    scale = target_vol / vol.replace(0, np.nan)
    return scale.clip(upper=max_leverage).fillna(0.0)
