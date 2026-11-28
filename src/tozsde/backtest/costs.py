"""Tranzakciós költségmodell: jutalék + fél spread + slippage."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class CostModel:
    """Költségek bázispontban (1 bp = 0,01%).

    Az alapértékek szándékosan NEM nullák: költség nélküli backtest
    szinte mindig túl optimista képet ad.
    """
    commission_bps: float = 5.0
    spread_bps: float = 5.0
    slippage_bps: float = 5.0

    @property
    def per_side_rate(self) -> float:
        """Egy oldali (vétel VAGY eladás) költség arányban."""
        return (self.commission_bps + self.spread_bps / 2 + self.slippage_bps) / 1e4

    def cost(self, position: pd.Series) -> pd.Series:
        """Költség időszakonként a pozícióváltozás (turnover) arányában."""
        turnover = position.diff().abs().fillna(position.abs())
        return turnover * self.per_side_rate
