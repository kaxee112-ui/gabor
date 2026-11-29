"""Stop-loss és take-profit kezelés napi (OHLC) barokon, konzervatívan.

Napi adatból nem tudjuk, a barban mi történt előbb. Ezért:
  1. Ha a nyitó már átlépte a stopot (gap), a teljesítés a NYITÓ áron
     történik, nem a stop szintjén (a valóságban sem kapnánk jobbat).
  2. Ha ugyanabban a barban a stop és a take-profit is teljesülhetett,
     a STOP-ot feltételezzük (a rosszabb kimenetel).
  3. A stop szintje csak a belépéskor ismert adatból (belépő ár, előző
     napi ATR) számolható; trailing stopnál a csúcs is csak az előző
     barokig számít.
A stop-teljesítésre a CostModel slippage-e is ráterhelődik.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StopRule:
    """Százalékos szintek a belépő árhoz képest; None = kikapcsolva."""
    stop_loss_pct: float | None = 0.05
    take_profit_pct: float | None = None
    trailing: bool = False
    # stop / take-profit után ennyi barig nincs visszalépés ugyanabba az
    # irányba (hacsak a szignál közben nem vált); None = amíg a szignál nem vált
    reentry_bars: int | None = 5


def check_stop_exit(side: int, ref_price: float, bar_open: float, bar_high: float,
                    bar_low: float, rule: StopRule) -> tuple[str, float] | None:
    """Kilép-e a pozíció ebben a barban, és milyen áron.

    side: +1 long, -1 short.
    ref_price: long esetén a belépő ár (trailing-nél az eddigi csúcs záróár),
               short esetén a belépő ár (trailing-nél az eddigi mélypont).
    Visszaad: ("stop" | "take_profit", teljesítési ár) vagy None.
    """
    if side == 0:
        return None
    sl = tp = None
    if rule.stop_loss_pct is not None:
        sl = ref_price * (1 - side * rule.stop_loss_pct)
    if rule.take_profit_pct is not None:
        tp = ref_price * (1 + side * rule.take_profit_pct)

    if side > 0:
        if sl is not None and bar_open <= sl:
            return "stop", bar_open            # gap a stop alá
        if sl is not None and bar_low <= sl:
            return "stop", sl                  # stop elsőbbséget kap
        if tp is not None and bar_open >= tp:
            return "take_profit", bar_open
        if tp is not None and bar_high >= tp:
            return "take_profit", tp
    else:
        if sl is not None and bar_open >= sl:
            return "stop", bar_open
        if sl is not None and bar_high >= sl:
            return "stop", sl
        if tp is not None and bar_open <= tp:
            return "take_profit", bar_open
        if tp is not None and bar_low <= tp:
            return "take_profit", tp
    return None
