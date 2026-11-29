"""Szignál -> célsúly: súlyozás, volatilitás-célzás és súlykorlátok egy helyen.

Look-ahead szabály: a t sorban kiszámolt célsúly a t zárásáig ismert adatból
születik (a súly- és vol-becslés ráadásul `shift(1)`-gyel csak t-1-ig néz),
és a motor csak t+1 nyitón hajtja végre.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..risk import RiskLimits
from .sizing import volatility_target_scale
from .weights import equal_weights, inverse_volatility_weights

WEIGHTINGS = ("equal", "inverse_vol")
REBALANCE = ("daily", "weekly", "monthly")


@dataclass(frozen=True)
class PortfolioRules:
    weighting: str = "inverse_vol"   # "equal" | "inverse_vol"
    vol_lookback: int = 63           # inverz vol súlyhoz
    target_vol: float | None = 0.15  # eszközönkénti évesített célvol; None = kikapcsolva
    target_vol_lookback: int = 21
    rebalance: str = "weekly"        # méret-igazítás gyakorisága (irányváltás mindig azonnal)

    def __post_init__(self):
        if self.weighting not in WEIGHTINGS:
            raise ValueError(f"Ismeretlen súlyozás: {self.weighting!r} ({', '.join(WEIGHTINGS)})")
        if self.rebalance not in REBALANCE:
            raise ValueError(f"Ismeretlen rebalance: {self.rebalance!r} ({', '.join(REBALANCE)})")


def target_weights(signals: pd.DataFrame, closes: pd.DataFrame,
                   rules: PortfolioRules = PortfolioRules(),
                   limits: RiskLimits = RiskLimits(),
                   periods_per_year: int = 252) -> pd.DataFrame:
    """Előjeles célsúly eszközönként (a tőke arányában).

    súly = irány (-1/0/+1) * alap súly (egyenlő / inverz vol) * vol-target szorzó,
    utána |súly| <= max_position_weight, és sum|súly| <= max_gross_exposure,
    végül * |jel| (köztes jel, pl. 0.5 = a teljes méret fele).
    A korlátok miatt kimaradó rész készpénzben marad (nincs újraelosztás).
    """
    signals = signals.reindex(columns=closes.columns).fillna(0.0)
    rets = closes.pct_change(fill_method=None)
    if rules.weighting == "equal":
        base = equal_weights(rets)
    else:
        base = inverse_volatility_weights(rets, rules.vol_lookback)
    if rules.target_vol:
        scale = pd.DataFrame({c: volatility_target_scale(
            rets[c], rules.target_vol, rules.target_vol_lookback, 1.0, periods_per_year)
            for c in closes.columns}, index=closes.index)
    else:
        scale = pd.DataFrame(1.0, index=closes.index, columns=closes.columns)
    sig = signals.clip(-1.0, 1.0)
    w = np.sign(sig) * base * scale
    w = w.clip(lower=-limits.max_position_weight, upper=limits.max_position_weight)
    gross = w.abs().sum(axis=1)
    over = (gross / limits.max_gross_exposure).clip(lower=1.0)
    # részleges jel (pl. vészfék 0.5) a korlátok UTÁN szoroz: a "teljes" pozíció fele
    return (w.div(over, axis=0) * sig.abs()).fillna(0.0)


def rebalance_days(index: pd.DatetimeIndex, rule: str) -> pd.Series:
    """True azokon a napokon, amelyek egy új hét / hónap első kereskedési napjai.
    Csak a naptárat nézi (az előre ismert), nem az adatot."""
    if rule == "daily" or len(index) == 0:
        return pd.Series(True, index=index)
    local = index.tz_localize(None) if index.tz is not None else index
    key = local.to_period("W" if rule == "weekly" else "M")
    first = pd.Series(key, index=index).ne(pd.Series(key, index=index).shift(1))
    return first
