"""Tőzsde: árfolyam- és hír-sentiment alapú döntéstámogató rendszer.

Modulok:
    data        - adatgyűjtés (árfolyam, hírek)
    nlp         - hír-hangulatelemzés és időhelyes összefésülés
    portfolio   - súlyozás, pozícióméretezés
    risk        - stop-loss, take-profit, pozíció- és drawdown-limitek
    backtest    - szignál -> pozíció -> eredmény, költségekkel
    metrics     - kockázattal korrigált teljesítménymutatók
    validation  - walk-forward és TimeSeriesSplit

FIGYELEM: Döntéstámogató eszköz. A backtest eredménye nem garancia a jövőre.
"""

__version__ = "0.1.0"
