"""Kitörés-gyanú próbája: mi történt a jelölés utáni 5 és 10 napban?

    python -m tozsde.backtest.breakout

A nem friss részvényeken (data.new_tickers nélkül), a config kezdetétől.
Jel a t napon (zárásig ismert adat), belépés t+1 nyitón, kilépés t+H zárón,
oda-vissza költséggel (jutalék + csúszás oldalanként, plusz a teljes spread).
Összevetés: minden nap (véletlen belépés), csak "csúcs közelében", és a jel
forgalommal megerősítve. A napok átfedhetnek, ezért ez leíró statisztika.
"""
from __future__ import annotations

import pandas as pd

from ..config import load_config, new_tickers
from ..data import price_provider_from_config
from ..report.daily import report_settings
from ..report.indicators import _price, breakout_frame

HORIZONS = (5, 10)


def forward(df: pd.DataFrame, cost: float, params: dict) -> pd.DataFrame:
    """Naponként: jelek és a következő H nap kimenete (csak elemzéshez, a jövőt nézi)."""
    p = _price(df)
    entry = (df["open"] * p / df["close"]).shift(-1)  # korrigált t+1 nyitó
    out = breakout_frame(df, **params)
    hi, lo = p.rolling(params["window"]).max(), p.rolling(params["window"]).min()
    for h in HORIZONS:
        out[f"ret{h}"] = p.shift(-h) / entry - 1 - cost
        out[f"up{h}"] = p[::-1].rolling(h).max()[::-1].shift(-1) > hi
        out[f"down{h}"] = p[::-1].rolling(h).min()[::-1].shift(-1) < lo
    return out.dropna(subset=[f"ret{h}" for h in HORIZONS] + ["res"])


def summary(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    allf = pd.concat(frames.values())
    groups = {"minden nap (véletlen)": slice(None),
              "csak csúcs közelében": allf["near"].to_numpy(),
              "JEL: szűk sáv + csúcs közelében": allf["signal"].to_numpy(),
              "JEL + megugró forgalom": (allf["signal"] & allf["vol_up"]).to_numpy()}
    rows = {}
    for name, m in groups.items():
        g = allf[m]
        r = {"db": len(g)}
        for h in HORIZONS:
            r[f"kitörés fel {h}n"] = g[f"up{h}"].mean()
            r[f"kitörés le {h}n"] = g[f"down{h}"].mean()
            r[f"átl. nettó {h}n"] = g[f"ret{h}"].mean()
            r[f"pozitív {h}n"] = (g[f"ret{h}"] > 0).mean()
        rows[name] = r
    # részvényenként: a jel átlaga jobb-e a saját "minden nap" átlagánál (10 nap)
    better = [f.loc[f["signal"], "ret10"].mean() > f["ret10"].mean()
              for f in frames.values() if f["signal"].sum() >= 5]
    out = pd.DataFrame(rows).T
    out.attrs["better"] = (sum(better), len(better))
    return out


def fmt(t: pd.DataFrame) -> str:
    t = t.copy()
    for c in t.columns:
        t[c] = t[c].map(lambda v: f"{int(v)}" if c == "db" else f"{v * 100:+.2f}%" if "nettó" in c
                        else f"{v * 100:.0f}%")
    b, n = t.attrs.get("better", (0, 0))
    return t.to_string() + f"\nA jel {b} / {n} részvényen volt jobb a saját véletlen napjainál (10 nap)."


def main() -> int:
    cfg = load_config()
    d, bt = cfg["data"], cfg["backtest"]
    cost = (2 * (bt["commission_bps"] + bt["slippage_bps"]) + bt["spread_bps"]) / 1e4
    params = report_settings(cfg)["breakout"]
    fresh = set(new_tickers(cfg))
    tickers = [t for t in d["tickers"] if t.upper() not in fresh]
    prov = price_provider_from_config(cfg)
    frames = {}
    for t in tickers:
        try:
            frames[t] = forward(prov.get_prices(t, d["start"], d.get("end"), "1d"), cost, params)
        except Exception as e:  # noqa: BLE001
            print(f"{t}: kimaradt ({e})")
    allf = pd.concat(frames.values())
    print(f"Kitörés-gyanú próba: {len(frames)} részvény, {d['start']} óta, "
          f"oda-vissza költség {cost:.2%}. Nem vételi / eladási jelzés.\n")
    split = pd.Timestamp("2022-01-01", tz=allf.index.tz)
    for name, sel in (("TELJES IDŐSZAK", lambda f: f), ("2022 ELŐTT", lambda f: f[f.index < split]),
                      ("2022-TŐL", lambda f: f[f.index >= split])):
        print(f"== {name} ==\n{fmt(summary({t: sel(f) for t, f in frames.items()}))}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
