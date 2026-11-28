"""Teljesítménymutatók időszaki (pl. napi) nettó hozamsorból.

Minden függvény költségek UTÁNI hozamot vár.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _excess(returns: pd.Series, risk_free_rate: float, periods: int) -> pd.Series:
    return returns.dropna() - risk_free_rate / periods


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0,
                 periods_per_year: int = 252) -> float:
    """Évesített Sharpe: átlagos többlethozam / szórás."""
    ex = _excess(returns, risk_free_rate, periods_per_year)
    sd = ex.std(ddof=1)
    if len(ex) < 2 or sd == 0 or np.isnan(sd):
        return float("nan")
    return float(ex.mean() / sd * np.sqrt(periods_per_year))


def sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.0,
                  periods_per_year: int = 252) -> float:
    """Évesített Sortino: csak a lefelé mozgás (downside deviation) számít kockázatnak."""
    ex = _excess(returns, risk_free_rate, periods_per_year)
    downside = np.sqrt((np.minimum(ex, 0.0) ** 2).mean())
    if len(ex) < 2 or downside == 0:
        return float("nan")
    return float(ex.mean() / downside * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    """Legnagyobb csúcstól mért visszaesés (negatív szám, pl. -0.25 = -25%)."""
    equity = (1 + returns.fillna(0)).cumprod()
    dd = equity / equity.cummax() - 1
    return float(dd.min())


def profit_factor(returns: pd.Series) -> float:
    """Bruttó nyereség / bruttó veszteség. >1 nyereséges; inf, ha nincs veszteség."""
    r = returns.dropna()
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    if losses == 0:
        return float("inf") if gains > 0 else float("nan")
    return float(gains / losses)


def summary(returns: pd.Series, risk_free_rate: float = 0.0,
            periods_per_year: int = 252) -> dict[str, float]:
    """Összesítő riport a kötelező mutatókkal."""
    r = returns.dropna()
    total = float((1 + r).prod() - 1)
    years = len(r) / periods_per_year
    cagr = float((1 + total) ** (1 / years) - 1) if years > 0 and total > -1 else float("nan")
    return {
        "total_return": total,
        "cagr": cagr,
        "sharpe": sharpe_ratio(r, risk_free_rate, periods_per_year),
        "sortino": sortino_ratio(r, risk_free_rate, periods_per_year),
        "max_drawdown": max_drawdown(r),
        "profit_factor": profit_factor(r),
    }
