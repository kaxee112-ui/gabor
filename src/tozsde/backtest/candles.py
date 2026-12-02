"""Japán gyertyaalakzatok próbája: mi történt az alakzat utáni 2 és 5 napban?

    python -m tozsde.backtest.candles

Ugyanaz a módszer, mint a kitörés-próbánál (backtest.breakout): jel a t napon,
belépés t+1 nyitón, kilépés t+H zárón, oda-vissza költséggel. Esést jósló
alakzatnál az a "jó", ha a vétel hozama a véletlen napoké alatt marad.

Eredmény (2026-12-02, 80 részvény, 2018 óta): egyik alakzat sem ad megbízható
előnyt; a 2022 előtti és utáni időszak gyakran ellentmond (pl. hajnalcsillag
5 nap: +0,25% majd -0,75%). Csak tájékoztató címke, a becslésbe nem került.
"""
from __future__ import annotations

import pandas as pd

from ..config import load_config, new_tickers
from ..data import price_provider_from_config
from ..report.indicators import CANDLES, _price, candle_patterns

HORIZONS = (2, 5)


def forward(df: pd.DataFrame, cost: float) -> pd.DataFrame:
    p = _price(df)
    entry = (df["open"] * p / df["close"]).shift(-1)
    out = candle_patterns(df)
    for h in HORIZONS:
        out[f"ret{h}"] = p.shift(-h) / entry - 1 - cost
    return out.dropna()


def summary(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    allf = pd.concat(frames.values())
    rows = {"minden nap (véletlen)": allf}
    rows.update({f"{k} ({'fel' if d > 0 else 'le'})": allf[allf[k]] for k, d in CANDLES.items()})
    base = {h: allf[f"ret{h}"].mean() for h in HORIZONS}
    out = {}
    for name, g in rows.items():
        r = {"db": len(g)}
        for h in HORIZONS:
            r[f"átl. nettó {h}n"] = g[f"ret{h}"].mean()
            r[f"eltérés {h}n"] = g[f"ret{h}"].mean() - base[h]
            r[f"pozitív {h}n"] = (g[f"ret{h}"] > 0).mean()
        out[name] = r
    return pd.DataFrame(out).T


def fmt(t: pd.DataFrame) -> str:
    t = t.copy()
    for c in t.columns:
        t[c] = t[c].map(lambda v: f"{int(v)}" if c == "db" else "-" if v != v
                        else f"{v * 100:.0f}%" if "pozitív" in c else f"{v * 100:+.2f}%")
    return t.to_string()


def main() -> int:
    cfg = load_config()
    d, bt = cfg["data"], cfg["backtest"]
    cost = (2 * (bt["commission_bps"] + bt["slippage_bps"]) + bt["spread_bps"]) / 1e4
    fresh = set(new_tickers(cfg))
    prov = price_provider_from_config(cfg)
    frames = {}
    for t in [t for t in d["tickers"] if t.upper() not in fresh]:
        try:
            frames[t] = forward(prov.get_prices(t, d["start"], d.get("end"), "1d"), cost)
        except Exception as e:  # noqa: BLE001
            print(f"{t}: kimaradt ({e})")
    allf = pd.concat(frames.values())
    print(f"Gyertyaalakzat-próba: {len(frames)} részvény, {d['start']} óta, "
          f"oda-vissza költség {cost:.2%}. Nem vételi / eladási jelzés.\n")
    split = pd.Timestamp("2022-01-01", tz=allf.index.tz)
    for name, sel in (("TELJES IDŐSZAK", lambda f: f), ("2022 ELŐTT", lambda f: f[f.index < split]),
                      ("2022-TŐL", lambda f: f[f.index >= split])):
        print(f"== {name} ==\n{fmt(summary({t: sel(f) for t, f in frames.items()}))}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
