"""Eszközsúlyozás.

Look-ahead szabály: a t napi súly csak a t-1 zárásáig ismert hozamokból
számolható. Ezért minden becslés `.shift(1)`-gyel készül.

Overfitting ellen szándékosan egyszerű módszerek: egyenlő súly és inverz
volatilitás. A Markowitz-féle átlag-variancia optimalizálás a várható hozam
becslési hibájára nagyon érzékeny; csak walk-forward validációval, és ha
egyáltalán, súlykorlátokkal érdemes később kipróbálni.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def equal_weights(returns: pd.DataFrame) -> pd.DataFrame:
    """1/N súly minden olyan eszközre, amelynek van előző napi adata."""
    avail = returns.shift(1).notna().astype(float)
    return avail.div(avail.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


def inverse_volatility_weights(returns: pd.DataFrame, lookback: int = 63) -> pd.DataFrame:
    """Súly ~ 1 / gördülő szórás, a t-1-ig ismert adatokból; soronként 1-re normálva."""
    vol = returns.rolling(lookback, min_periods=lookback).std().shift(1)
    inv = 1.0 / vol.replace(0, np.nan)
    return inv.div(inv.sum(axis=1), axis=0).fillna(0.0)


def apply_weight_caps(weights: pd.DataFrame, max_weight: float) -> pd.DataFrame:
    """Egy eszköz súlya legfeljebb `max_weight`; a többlet készpénzben marad
    (nem osztjuk újra, így a korlát garantáltan teljesül)."""
    return weights.clip(upper=max_weight)
