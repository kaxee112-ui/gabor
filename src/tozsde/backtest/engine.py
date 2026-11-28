"""Backtest motor interfész.

Időzítési szabály (look-ahead ellen):
    A t bar zárásakor ismert adatokból született szignál legkorábban
    t+1-en kerül végrehajtásra. A motor ezért a pozíciót mindig eltolja:
        position = signal.shift(1)
    A stratégiának ezt NEM kell magának megcsinálnia, és nem is szabad
    (dupla eltolás). A motor felel érte, egy helyen.

Feldolgozási sorrend barokként (minden lépés csak t-1-ig ismert adatot lát):
    1. Strategy.generate_signals      -> nyers irány (-1/0/+1)
    2. portfolio: súlyozás + méretezés -> célsúly (inverz vol, vol-target)
    3. risk.RiskLimits                 -> súlykorlát, bruttó kitettség, DD-kapcsoló
    4. végrehajtás t+1 nyitón, CostModel költségekkel
    5. risk.check_stop_exit            -> intrabar stop/take-profit, konzervatívan
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd

from ..risk import RiskLimits, StopRule
from .costs import CostModel


class Strategy(ABC):
    """Szabályalapú stratégia. Egyszerű, kevés paraméter (Occam borotvája)."""

    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Célpozíció barokként: -1 (short), 0 (nincs), +1 (long).

        Csak az adott sorig ismert adatot használhatja (rolling, nem center=True).
        """


@dataclass
class BacktestResult:
    returns: pd.Series                # nettó, költségek utáni hozam
    gross_returns: pd.Series          # költség előtti hozam (összehasonlításhoz)
    positions: pd.Series
    costs: pd.Series
    trades: pd.DataFrame | None = None  # belépés, kilépés, ok (signal/stop/take_profit)
    metrics: dict = field(default_factory=dict)


def run_backtest(data: pd.DataFrame, strategy: Strategy,
                 costs: CostModel = CostModel(),
                 limits: RiskLimits = RiskLimits(),
                 stop_rule: StopRule | None = StopRule()) -> BacktestResult:
    """Futtatja a stratégiát; implementáció a backtest modul lépésében."""
    raise NotImplementedError("A backtest modul lépésében készül el.")
