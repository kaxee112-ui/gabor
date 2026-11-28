"""Portfólió-szintű kockázati limitek."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class RiskLimits:
    max_position_weight: float = 0.25   # egy eszköz max. aránya a tőkéből
    max_gross_exposure: float = 1.0     # sum(|súly|); 1.0 = nincs tőkeáttétel
    max_drawdown_stop: float | None = 0.20  # e fölötti visszaesésnél kiszállás
    cooldown_bars: int = 20             # kiszállás után ennyi bar szünet


def drawdown_breaker(returns: pd.Series, max_dd: float, cooldown: int = 20) -> pd.Series:
    """0/1 kapcsoló: 0, ha a stratégia visszaesése elérte a `max_dd`-t, és
    utána `cooldown` baron át. Look-ahead nélkül: a t napi döntés a t-1
    zárásáig ismert equity-ből születik.

    Megjegyzés: ez a nettó stratégia-hozamon fut, így a motor iteratívan
    alkalmazza (a kapcsoló visszahat a hozamra). Ez a függvény az egyszerű,
    utólagos változat elemzéshez.
    """
    r = returns.fillna(0.0)
    switch = pd.Series(1.0, index=r.index)
    equity, peak, pause = 1.0, 1.0, 0
    for i, ret in enumerate(r.to_numpy()):
        if pause > 0:
            switch.iloc[i] = 0.0
            pause -= 1
            if pause == 0:
                peak = equity  # újraindulás: új csúcstól mérünk
            continue
        equity *= 1 + ret
        peak = max(peak, equity)
        if equity / peak - 1 <= -max_dd:
            pause = cooldown   # a KÖVETKEZŐ bartól állunk ki
    return switch
