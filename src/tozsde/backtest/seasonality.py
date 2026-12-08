"""Havi szezonalitás: melyik hónapban emelkedtek legjobban a részvények?

    python -m tozsde.backtest.seasonality

Hónapvégi (osztalékkal igazított) záróárakból havi hozam. Csak lezárt hónapok.
Friss bevezetések kimaradnak. Tájékoztató, kevés év: nem garancia.
"""
from __future__ import annotations

import pandas as pd
import yfinance as yf

from ..config import load_config, new_tickers, own_tickers

HONAP = ["jan", "febr", "márc", "ápr", "máj", "jún", "júl", "aug", "szept", "okt", "nov", "dec"]


def table(m: pd.DataFrame, stocks: list[str], own: list[str]) -> pd.DataFrame:
    s = m[stocks].stack().dropna()
    g = s.groupby(s.index.get_level_values(0).month)
    spx = m["^GSPC"].dropna()
    out = pd.DataFrame({
        "részv. átlag": g.mean(), "részv. medián": g.median(), "részv. plusz": g.apply(lambda x: (x > 0).mean()),
        "S&P átlag": spx.groupby(spx.index.month).mean(),
        "S&P plusz év": spx.groupby(spx.index.month).apply(lambda x: (x > 0).mean()),
    })
    for t in own:
        out[t] = m[t].groupby(m.index.month).mean()
    out.index = HONAP
    return out


def fmt(t: pd.DataFrame) -> str:
    return t.apply(lambda c: c.map(lambda v: "-" if v != v else f"{v:.0%}" if "plusz" in c.name
                                   else f"{v:+.1%}")).to_string()


def main() -> int:
    cfg = load_config()
    fresh = set(new_tickers(cfg))
    stocks = [t for t in cfg["data"]["tickers"] if t.upper() not in fresh]
    own = [t for t in own_tickers(cfg) if t in stocks]
    px = yf.download(stocks + ["^GSPC"], start="1999-12-01", auto_adjust=True, progress=False)["Close"]
    m = px.resample("ME").last().pct_change(fill_method=None)
    m = m[m.index < pd.Timestamp.today().normalize().replace(day=1)].iloc[1:]
    stocks = [t for t in stocks if t in m and m[t].notna().any()]
    print(f"Havi szezonalitás, {len(stocks)} részvény + S&P 500. Átlagos havi hozam és a pluszos "
          f"hónapok aránya. Tájékoztató, nem garancia.\n")
    for start in ("2018-01-01", "2000-01-01"):
        sub = m[m.index >= start]
        print(f"== {start[:4]} óta ({sub.index[0]:%Y-%m} – {sub.index[-1]:%Y-%m}) ==\n"
              f"{fmt(table(sub, stocks, own))}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
