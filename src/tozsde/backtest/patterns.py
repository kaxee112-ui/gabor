"""Ármintázat-próba (dupla alj, fej-váll, csatorna, zászló, range, háromszög, ék...).

    python -m tozsde.backtest.patterns

Fordulópontok (pivot): az a záróár, ami K nappal előtte és utána is a legmagasabb
(legalacsonyabb); csak K nappal később ismert, így a t napi jel csak t-K-ig nézett
pivotot használ. Alakzat az utolsó 2-3 csúcs és mélypont viszonyából, a jel az a nap,
amikor a záróár először áttöri a vonalat (nyakvonal, csatorna- vagy sávhatár).
Belépés t+1 nyitón, kilépés t+H zárón, oda-vissza költséggel, a véletlen napokhoz mérve.
Esést jósló alakzatnál az a "jó", ha a vétel hozama a véletlen napoké alatt marad.

Eredmény (2026-12-03, 80 részvény, 2018 óta): a többség zaj. Mindkét időszakban a
jó irányba csak az eső csatornából felfelé kitörés (+1,2% / 20 nap, 418 db) és a
fej-váll (-1,5% / 20 nap, 119 db) mutatott, gyengén; az eső háromszög, a fordított
fej-váll és az emelkedő háromszög inkább fordítva működött. A becslésbe nem került.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import load_config, new_tickers
from ..data import price_provider_from_config
from ..report.indicators import _price

HORIZONS = (5, 10, 20)
K, EQ, MAXAGE, POLE = 5, 0.03, 40, 0.08
PATTERNS = {"dupla alj": 1, "fordított fej-váll": 1, "eső csatorna, kitörés fel": 1, "bika zászló": 1,
            "bika range": 1, "bika pennant": 1, "emelkedő háromszög": 1, "eső ék": 1,
            "dupla tető": -1, "fej-váll": -1, "emelkedő csatorna, letörés": -1, "medve zászló": -1,
            "medve range": -1, "medve pennant": -1, "eső háromszög": -1, "emelkedő ék": -1}


def _slope(a, b):
    """'flat' ha 3%-on belül egyformák, különben 'up'/'down'; plusz napi %-os meredekség."""
    (i1, v1), (i2, v2) = a, b
    s = (v2 / v1 - 1) / (i2 - i1)
    return ("flat" if abs(v2 / v1 - 1) < EQ else "up" if v2 > v1 else "down"), s


def _line(a, b, t):
    (i1, v1), (i2, v2) = a, b
    return v2 + (v2 - v1) / (i2 - i1) * (t - i2)


def detect(p: np.ndarray) -> dict[str, np.ndarray]:
    """Naponként: melyik alakzat törte át a vonalát a t napon (csak t-ig ismert adatból)."""
    n = len(p)
    out = {k: np.zeros(n, bool) for k in PATTERNS}
    win = 2 * K + 1
    roll = pd.Series(p).rolling(win, center=True)
    ph = np.flatnonzero(p == roll.max().to_numpy())
    pl = np.flatnonzero(p == roll.min().to_numpy())
    for t in range(win + 20, n):
        hs = [(i, p[i]) for i in ph[ph <= t - K - 1][-3:]]  # pivot t-K-1-ig: t-1-en is ismert
        ls = [(i, p[i]) for i in pl[pl <= t - K - 1][-3:]]
        if len(hs) < 3 or len(ls) < 3 or min(hs[-2][0], ls[-2][0]) < t - MAXAGE:
            continue
        c, c0 = p[t], p[t - 1]

        def up(lv):
            return c > lv[0] and c0 <= lv[1]

        def dn(lv):
            return c < lv[0] and c0 >= lv[1]

        H1, H2, L1, L2 = hs[-2], hs[-1], ls[-2], ls[-1]
        # dupla alj/tető: két közel egyforma mélypont/csúcs, köztük a nyakvonal
        if L1[0] < H2[0] < L2[0] and _slope(L1, L2)[0] == "flat" and H2[1] > max(L1[1], L2[1]) * (1 + EQ):
            out["dupla alj"][t] = up((H2[1], H2[1]))
        if H1[0] < L2[0] < H2[0] and _slope(H1, H2)[0] == "flat" and L2[1] < min(H1[1], H2[1]) * (1 - EQ):
            out["dupla tető"][t] = dn((L2[1], L2[1]))
        # fej-váll: három csúcs, a középső a legmagasabb, a vállak egyformák
        A, B, C = hs
        if A[1] * (1 + EQ) < B[1] > C[1] * (1 + EQ) and _slope(A, C)[0] == "flat":
            neck = min(v for i, v in ls if A[0] < i < C[0]) if any(A[0] < i < C[0] for i, _ in ls) else None
            if neck is not None:
                out["fej-váll"][t] = dn((neck, neck))
        A, B, C = ls
        if A[1] * (1 - EQ) > B[1] < C[1] * (1 - EQ) and _slope(A, C)[0] == "flat":
            neck = max(v for i, v in hs if A[0] < i < C[0]) if any(A[0] < i < C[0] for i, _ in hs) else None
            if neck is not None:
                out["fordított fej-váll"][t] = up((neck, neck))
        # vonalas alakzatok az utolsó két csúcsra és mélypontra
        (hk, hsl), (lk, lsl) = _slope(H1, H2), _slope(L1, L2)
        top = (_line(H1, H2, t), _line(H1, H2, t - 1))
        bot = (_line(L1, L2, t), _line(L1, L2, t - 1))
        s0 = min(H1[0], L1[0])
        pole = p[s0] / p[max(s0 - 15, 0)] - 1
        parallel = hsl * lsl > 0 and 0.5 < hsl / lsl < 2
        if hk == lk == "flat":
            out["bika range"][t], out["medve range"][t] = up(top), dn(bot)
        elif hk == lk == "down" and parallel:
            out["bika zászló" if pole > POLE else "eső csatorna, kitörés fel"][t] = up(top)
        elif hk == lk == "up" and parallel:
            out["medve zászló" if pole < -POLE else "emelkedő csatorna, letörés"][t] = dn(bot)
        elif hk == "down" and lk == "up":
            if pole > POLE:
                out["bika pennant"][t] = up(top)
            elif pole < -POLE:
                out["medve pennant"][t] = dn(bot)
        elif hk == "flat" and lk == "up":
            out["emelkedő háromszög"][t] = up(top)
        elif hk == "down" and lk == "flat":
            out["eső háromszög"][t] = dn(bot)
        elif hk == lk == "down" and hsl < lsl:
            out["eső ék"][t] = up(top)
        elif hk == lk == "up" and lsl > hsl:
            out["emelkedő ék"][t] = dn(bot)
    return out


def forward(df: pd.DataFrame, cost: float) -> pd.DataFrame:
    p = _price(df)
    entry = (df["open"] * p / df["close"]).shift(-1)
    out = pd.DataFrame(detect(p.to_numpy()), index=df.index)
    for h in HORIZONS:
        out[f"ret{h}"] = p.shift(-h) / entry - 1 - cost
    return out.dropna()


def summary(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    allf = pd.concat(frames.values())
    base = {h: allf[f"ret{h}"].mean() for h in HORIZONS}
    rows = {"minden nap (véletlen)": allf}
    rows.update({f"{k} ({'fel' if d > 0 else 'le'})": allf[allf[k]] for k, d in PATTERNS.items()})
    out = {}
    for name, g in rows.items():
        r = {"db": len(g)}
        for h in HORIZONS:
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
    print(f"Ármintázat-próba: {len(frames)} részvény, {d['start']} óta, oda-vissza költség {cost:.2%}.\n"
          f"Az 'eltérés' a véletlen napok átlagához képest (nettó). Nem vételi / eladási jelzés.\n")
    split = pd.Timestamp("2022-01-01", tz=allf.index.tz)
    for name, sel in (("TELJES IDŐSZAK", lambda f: f), ("2022 ELŐTT", lambda f: f[f.index < split]),
                      ("2022-TŐL", lambda f: f[f.index >= split])):
        print(f"== {name} ==\n{fmt(summary({t: sel(f) for t, f in frames.items()}))}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
