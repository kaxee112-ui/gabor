"""A böngészős felület "várható vesztesek / nyertesek" becslése és a találati arány.

Tájékoztató becslés, NEM megbízható előrejelzés és nem vételi / eladási jelzés:
a backtest szerint a hírhangulatból nem jött ki kimutatható előny.

Look-ahead védelem:
    * A becslés a célnap nyitása (9:30 New York) ELŐTT készül, és időbélyeggel
      mentődik (data_cache/becslesek/<célnap>.json). Egy napra csak egyszer
      mentünk, a fájlt később nem írjuk felül.
    * Ami nyitás után készül, azt "késői" jelöléssel mentjük, és a találati
      arányba nem számít bele.
    * A valóságot (záróár-változás) csak a célnap zárása után vetjük össze.

A becslés szándékosan egyszerű (overfitting ellen):
    közép = nyitás előtti mozgás + k * napi volatilitás * hangulat-z (levágva ±2)
    sáv   = közép ± w * napi volatilitás
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

NY = "America/New_York"
OPEN_TIME = "09:30"
CLOSE_TIME = "16:00"

DEFAULTS = {
    "sent_weight": 0.25,   # k: a hangulat súlya napi volatilitás-egységben
    "band_width": 0.5,     # w: a sáv fél szélessége napi volatilitás-egységben
    "z_clip": 2.0,
    "top_n": 5,            # ennyi várható vesztes / nyertes
    "min_news": 5,         # ennél kevesebb friss hír: "kevés hír" (az indoklásban ellene szól)
}


def _f(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


# NYSE zárva (teljes nap). Évente bővíteni: nyse.com/markets/hours-calendars
HOLIDAYS = {
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19",
    "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18",
    "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
}


def is_trading_day(d: pd.Timestamp) -> bool:
    """Hétköznap, és nem amerikai tőzsdei ünnepnap."""
    return d.weekday() < 5 and f"{d:%Y-%m-%d}" not in HOLIDAYS


def target_session(now: pd.Timestamp) -> pd.Timestamp:
    """Melyik kereskedési napra szól a most készülő becslés (dátum, NY szerint).

    Hétköznap nyitás előtt: ma. Nyitás után, hétvégén: a következő hétköznap.
    """
    now = now.tz_convert(NY)
    d = now.normalize()
    if is_trading_day(d) and now < d + pd.Timedelta(OPEN_TIME + ":00"):
        return d
    d += pd.Timedelta(days=1)
    while not is_trading_day(d):
        d += pd.Timedelta(days=1)
    return d


def session_open(day: pd.Timestamp) -> pd.Timestamp:
    day = pd.Timestamp(day)
    if day.tzinfo is None:
        day = day.tz_localize(NY)
    return day.tz_convert(NY).normalize() + pd.Timedelta(OPEN_TIME + ":00")


def estimate_one(row: dict[str, Any], st: dict[str, Any]) -> dict[str, Any]:
    """Egy részvény becslése. row: ticker, own, vol (évesített), fresh_z, z,
    reliable, fresh_count, pre (nyitás előtti változás, tört, lehet NaN), trend."""
    vol_d = _f(row.get("vol")) / math.sqrt(252)
    n = _f(row.get("fresh_count"))
    n = 0 if math.isnan(n) else int(n)
    z = _f(row.get("fresh_z"))
    src = "friss hírek"
    if math.isnan(z) and row.get("reliable", True):
        z, src = _f(row.get("z")), "hírhangulat"
    z = 0.0 if math.isnan(z) else max(-st["z_clip"], min(st["z_clip"], z))
    pre = _f(row.get("pre"))
    pre = 0.0 if math.isnan(pre) else pre
    if math.isnan(vol_d) or vol_d <= 0:  # pl. pár napja forgó új részvény
        return {"ticker": row["ticker"], "own": bool(row.get("own")), "center": pre, "lo": math.nan,
                "hi": math.nan, "z": z, "pre": pre, "fresh_count": n, "signal": False,
                "reason": "Nincs jelzés: kevés árfolyamadat (új részvény)"}
    center = pre + st["sent_weight"] * vol_d * z
    hw = st["band_width"] * vol_d
    # tényezők: (szöveg, irány) +1 = felfelé, -1 = lefelé, 0 = bizonytalanság
    f: list[tuple[str, int]] = []
    if abs(z) >= 0.5:
        f.append((f"{src} {'pozitív' if z > 0 else 'negatív'} ({n} friss hír)", 1 if z > 0 else -1))
    else:
        f.append(("gyenge hírhangulat", 0))
    if n < st["min_news"]:
        f.append((f"kevés friss hír ({n})", 0))
    if abs(pre) >= 0.003:
        f.append((f"nyitás előtt {pre * 100:+.1f}%".replace(".", ","), 1 if pre > 0 else -1))
    trend = row.get("trend")
    if trend in ("emelkedő", "csökkenő"):
        f.append((f"{trend} trend", 1 if trend == "emelkedő" else -1))
    signal = abs(z) >= 0.5 or abs(pre) >= 0.003
    d = 1 if center > 0 else -1
    pro = [t for t, s in f if s == d]
    con = [t for t, s in f if s != d]
    reason = (f"Mellette: {', '.join(pro) or '–'} · Ellene: {', '.join(con) or '–'}" if signal
              else "Nincs jelzés: " + ", ".join(t for t, s in f if s == 0))
    return {"ticker": row["ticker"], "own": bool(row.get("own")), "center": center,
            "lo": center - hw, "hi": center + hw, "z": z, "pre": pre, "fresh_count": n,
            "signal": signal, "reason": reason}


def make_estimates(rows: Iterable[dict[str, Any]], now: pd.Timestamp,
                   settings: dict[str, Any] | None = None) -> dict[str, Any]:
    st = {**DEFAULTS, **(settings or {})}
    items = [estimate_one(r, st) for r in rows]
    items.sort(key=lambda e: e["center"])
    # csak ahol van jel (hangulat vagy nyitás előtti mozgás); a többi "nincs jelzés"
    strong = [e for e in items if e["signal"]]
    n = int(st["top_n"])
    losers = [e for e in strong if e["center"] < 0][:n]
    winners = [e for e in reversed(strong) if e["center"] > 0][:n]
    target = target_session(now)
    zs = [e["z"] for e in items]
    return {
        "target_date": f"{target:%Y-%m-%d}",
        "created_at": now.tz_convert(NY).isoformat(),
        "before_open": bool(now < session_open(target)),
        "losers": losers, "winners": winners, "all": items,
        "no_signal": [e["ticker"] for e in items if not e["signal"]],
        "summary": {"mean_z": sum(zs) / len(zs) if zs else math.nan,
                    "news": sum(e["fresh_count"] for e in items), "tickers": len(items)},
    }


class EstimateStore:
    """Napi becslések JSON-fájlokban. Egy napra csak az első mentés marad meg."""

    def __init__(self, directory: str | Path):
        self.dir = Path(directory)

    def path(self, day: str) -> Path:
        return self.dir / f"{day}.json"

    def load(self, day: str) -> dict[str, Any] | None:
        try:
            return json.loads(self.path(day).read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return None

    def save_first(self, est: dict[str, Any]) -> dict[str, Any]:
        """Elmenti, ha arra a napra még nincs mentés; különben a régit adja vissza."""
        old = self.load(est["target_date"])
        if old is not None:
            return old
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path(est["target_date"]).with_suffix(".tmp")
        tmp.write_text(json.dumps(est, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        tmp.replace(self.path(est["target_date"]))
        return est

    def days(self) -> list[str]:
        if not self.dir.exists():
            return []
        return sorted(p.stem for p in self.dir.glob("*.json"))


def compare(est: dict[str, Any], actual: dict[str, float]) -> list[dict[str, Any]]:
    """A becslés sorai mellé a tényleges változás és az eltérés (százalékpont)."""
    out = []
    for e in est.get("losers", []) + est.get("winners", []):
        a = _f(actual.get(e["ticker"]))
        r = dict(e, actual=None if math.isnan(a) else a)
        if not math.isnan(a):
            r["in_band"] = e["lo"] <= a <= e["hi"]
            r["off"] = 0.0 if r["in_band"] else (a - e["lo"] if a < e["lo"] else a - e["hi"])
        out.append(r)
    return out


def hit_rate(store: EstimateStore, daily_close: pd.DataFrame, now: pd.Timestamp,
             days: int | None = None, last: bool = False) -> dict[str, Any]:
    """Az elmúlt `days` naptári nap (None = indulás óta; last = csak az utolsó
    lezárt nap) lezárt, nyitás előtt mentett becsléseinek
    találati aránya (valós záró-változás a sávban) és átlagos tévedése
    (|valós - közép|, százalékpontban).

    daily_close: napi záróárak (index: dátum, oszlop: ticker)."""
    now = now.tz_convert(NY)
    since = pd.Timestamp.min if days is None else (now - pd.Timedelta(days=days)).normalize().tz_localize(None)
    idx = pd.DatetimeIndex(daily_close.index).tz_localize(None).normalize() \
        if getattr(daily_close.index, "tz", None) is not None else pd.DatetimeIndex(daily_close.index).normalize()
    close = daily_close.copy()
    close.index = idx
    rets = close.pct_change(fill_method=None)
    hits = total = 0
    last_day = None
    errs: list[float] = []
    for day in reversed(store.days()):
        if last and total:
            break
        d = pd.Timestamp(day)
        if d < since or d not in rets.index:
            continue
        if now < d.tz_localize(NY) + pd.Timedelta(CLOSE_TIME + ":00"):
            continue   # még nem zárt
        est = store.load(day)
        if not est or not est.get("before_open"):
            continue
        for e in est.get("losers", []) + est.get("winners", []):
            a = _f(rets.loc[d].get(e["ticker"])) if e["ticker"] in rets.columns else math.nan
            if math.isnan(a):
                continue
            total += 1
            hits += int(e["lo"] <= a <= e["hi"])
            errs.append(abs(a - e["center"]))
            last_day = day
    return {"day": last_day if total else None, "hits": hits, "total": total,
            "rate": hits / total if total else None,
            "mean_error": sum(errs) / len(errs) if errs else None}
