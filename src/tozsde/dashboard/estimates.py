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


def estimate_one(row: dict[str, Any], st: dict[str, Any]) -> dict[str, Any] | None:
    """Egy részvény becslése. row: ticker, own, vol (évesített), fresh_z, z,
    fresh_count, pre (nyitás előtti változás, tört, lehet NaN)."""
    vol_d = _f(row.get("vol")) / math.sqrt(252)
    if math.isnan(vol_d) or vol_d <= 0:
        return None
    z = _f(row.get("fresh_z"))
    src = "friss hírek"
    if math.isnan(z):
        z, src = _f(row.get("z")), "hangulat"
    z = 0.0 if math.isnan(z) else max(-st["z_clip"], min(st["z_clip"], z))
    pre = _f(row.get("pre"))
    pre = 0.0 if math.isnan(pre) else pre
    center = pre + st["sent_weight"] * vol_d * z
    hw = st["band_width"] * vol_d
    reasons = []
    if z <= -0.5:
        reasons.append(f"{src}: negatív ({int(_f(row.get('fresh_count')) or 0)} friss hír)")
    elif z >= 0.5:
        reasons.append(f"{src}: pozitív ({int(_f(row.get('fresh_count')) or 0)} friss hír)")
    if abs(pre) >= 0.003:
        reasons.append(f"nyitás előtt {pre * 100:+.1f}%".replace(".", ","))
    return {"ticker": row["ticker"], "own": bool(row.get("own")), "center": center,
            "lo": center - hw, "hi": center + hw, "z": z, "pre": pre,
            "fresh_count": int(_f(row.get("fresh_count")) or 0) if not math.isnan(_f(row.get("fresh_count"))) else 0,
            "reason": ", ".join(reasons) or "nincs erős jel"}


def make_estimates(rows: Iterable[dict[str, Any]], now: pd.Timestamp,
                   settings: dict[str, Any] | None = None) -> dict[str, Any]:
    st = {**DEFAULTS, **(settings or {})}
    items = [e for e in (estimate_one(r, st) for r in rows) if e is not None]
    items.sort(key=lambda e: e["center"])
    # csak ahol van valami jel (hangulat vagy nyitás előtti mozgás), a rendezés után
    strong = [e for e in items if abs(e["z"]) >= 0.5 or abs(e["pre"]) >= 0.003]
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
