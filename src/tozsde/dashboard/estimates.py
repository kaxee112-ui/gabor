"""A böngészős felület "várható vesztesek / nyertesek" becslése, a belőle adott
"vétel ajánlott / eladás ajánlott / tartás" jelzés és a találati arány.

Tájékoztató ajánlás, NEM garancia: a backtest szerint a hírhangulatból nem jött
ki kimutatható előny a sima tartással szemben.

Look-ahead védelem:
    * A becslés a célnap nyitása (9:30 New York) ELŐTT készül, és időbélyeggel
      mentődik (data_cache/becslesek/<célnap>.json). Egy napra csak egyszer
      mentünk, a fájlt később nem írjuk felül.
    * Ami nyitás után készül, azt "késői" jelöléssel mentjük, és a találati
      arányba nem számít bele.
    * A valóságot (záróár-változás) csak a célnap zárása után vetjük össze.

A becslés szándékosan egyszerű (overfitting ellen):
    közép = b * nyitás előtti mozgás + k * napi volatilitás * hangulat-z (levágva ±2)
    sáv   = közép ± w * napi volatilitás

Tanulás (learn): a b és k súlyt a már lezárt napok becslése és valós
záró-változása alapján igazítja (gördülő ablak, legkisebb négyzetek). Kevés
napnál erősen a config alapértékéhez húz, és korlátok közt marad.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

NY = "America/New_York"
OPEN_TIME = "09:30"
CLOSE_TIME = "16:00"

DEFAULTS = {
    "sent_weight": 0.25,   # k: a hangulat súlya napi volatilitás-egységben
    "pre_weight": 1.0,     # b: a nyitás előtti mozgás súlya
    "band_width": 0.5,     # w: a sáv fél szélessége napi volatilitás-egységben
    "z_clip": 2.0,
    "top_n": 5,            # ennyi várható vesztes / nyertes
    "picks": 3,            # ennyi kiemelt ajánlás (heti 2-3 kötés)
    "min_news": 5,         # ennél kevesebb friss hír: "kevés hír" (az indoklásban ellene szól)
    "learn_window": 20,    # ennyi utolsó lezárt napból tanul (0 = nem tanul)
    "learn_min_days": 5,   # ennél kevesebb lezárt napnál az alapsúlyok maradnak
    "learn_prior_days": 20,  # ennyi "napnyi" súllyal húz az alapértékhez (lassú tanulás)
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
    center = st["pre_weight"] * pre + st["sent_weight"] * vol_d * z
    base = st.get("base", st)
    base_center = base["pre_weight"] * pre + base["sent_weight"] * vol_d * z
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
            "vol_d": vol_d, "base_center": base_center, "signal": signal, "reason": reason}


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
    for e in items:
        e["advice"] = advice(e)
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


def advice(e: dict[str, Any]) -> str:
    if not e.get("signal"):
        return "tartás"
    return "vétel ajánlott" if e["center"] > 0 else "eladás ajánlott"


def picks(items: list[dict[str, Any]], n: int = 3) -> list[dict[str, Any]]:
    """A legerősebb n jelzés (becslés / napi volatilitás). Eladás csak saját
    részvényre, mert ami nincs meg, azt nem lehet eladni."""
    ok = [e for e in items if e.get("signal") and _f(e.get("vol_d")) > 0
          and (e["center"] > 0 or e.get("own"))]
    return sorted(ok, key=lambda e: -abs(e["center"]) / e["vol_d"])[:n]


def advice_record(store: "EstimateStore", daily_close: pd.DataFrame, now: pd.Timestamp,
                  cost: float, n_picks: int = 3) -> dict[str, Any]:
    """Hogyan vált be eddig a jelzés: a lezárt, nyitás előtt mentett becslésekből
    (look-ahead nincs). Vétel: a napi változás, eladás: annak ellentettje,
    mindkettőből levonva egy kötés költségét. Összevetés: mindent tartva."""
    sig, top, hold, days = [], [], [], 0
    for _, est, r in _closed(store, daily_close, now):
        items = est.get("all", [])
        best = {e["ticker"] for e in picks(items, n_picks)}
        used = False
        for e in items:
            a = _f(r.get(e["ticker"]))
            if math.isnan(a):
                continue
            hold.append(a)
            if e.get("signal"):
                g = a if e["center"] > 0 else -a
                sig.append(g)
                used = True
                if e["ticker"] in best:
                    top.append(g)
        days += used

    def s(x):
        return {"n": len(x), "hits": sum(g > 0 for g in x),
                "net": sum(x) / len(x) - cost if x else None}
    return {"days": days, "cost": cost, "all": s(sig), "picks": s(top),
            "hold": sum(hold) / len(hold) if hold else None}


BACKTEST_NOTE = ("Backtest (49 részvény, 1 év, költségekkel): a hírhangulat +0,7%, "
                 "a sima tartás +9,2%, vagyis eddig egyik jel sem verte a tartást.")


def record_text(rec: dict[str, Any] | None) -> str:
    """Rövid magyar összefoglaló az advice_record eredményéből."""
    def p(x):
        return f"{x * 100:+.2f}%".replace(".", ",")
    if not rec or not rec["all"]["n"]:
        return "Eddigi beválás: még nincs lezárt nap a jelzéssel. " + BACKTEST_NOTE
    a, t = rec["all"], rec["picks"]
    out = (f"Eddigi beválás ({rec['days']} lezárt nap, kötésenként {p(rec['cost'])[1:]} költséggel): "
           f"a jelzések {a['hits']}/{a['n']} esetben mutattak jó irányt ({a['hits'] / a['n']:.0%}), "
           f"átlag nettó {p(a['net'])} kötésenként")
    if t["n"]:
        out += f"; a kiemeltek {t['hits']}/{t['n']}, átlag nettó {p(t['net'])}"
    if rec["hold"] is not None:
        out += f"; mindent tartva átlag {p(rec['hold'])} naponta"
    return out + ". " + BACKTEST_NOTE


def has_pre(est: dict[str, Any]) -> bool:
    """Látta-e a becslés a nyitás előtti mozgást."""
    return any(e.get("pre") for e in est.get("all", []))


def outdated(est: dict[str, Any] | None, now: pd.Timestamp, pre_from: str) -> bool:
    """Kell-e (újra) becsülni: nincs még, vagy a meglévő nem látta a nyitás előtti
    mozgást, pedig a célnapon `pre_from` (NY idő) és a nyitás között vagyunk."""
    if est is None:
        return True
    n = now.tz_convert(NY)
    start = n.normalize() + pd.Timedelta(pre_from + ":00")
    return not has_pre(est) and est["target_date"] == f"{n:%Y-%m-%d}" and start <= n < session_open(n.normalize())


class EstimateStore:
    """Napi becslések JSON-fájlokban. Az első mentés marad meg; csak a nyitás előtti
    mozgás nélkülit váltja le egy nyitás előtt készült, azt már látó becslés."""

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
        """Elmenti, ha arra a napra még nincs (vagy elavult) mentés; különben a régit adja vissza."""
        old = self.load(est["target_date"])
        if old is not None and (has_pre(old) or not (has_pre(est) and est.get("before_open"))):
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
    since = pd.Timestamp.min if days is None else \
        (now.tz_convert(NY) - pd.Timedelta(days=days)).normalize().tz_localize(None)
    hits = total = 0
    last_day = None
    errs: list[float] = []
    base_errs: list[float] = []
    for day, est, r in _closed(store, daily_close, now):
        if last and total:
            break
        if pd.Timestamp(day) < since:
            continue
        for e in est.get("losers", []) + est.get("winners", []):
            a = _f(r.get(e["ticker"]))
            if math.isnan(a):
                continue
            total += 1
            hits += int(e["lo"] <= a <= e["hi"])
            errs.append(abs(a - e["center"]))
            base_errs.append(abs(a - _f(e.get("base_center", e["center"]))))
            last_day = day
    return {"day": last_day if total else None, "hits": hits, "total": total,
            "rate": hits / total if total else None,
            "mean_error": sum(errs) / len(errs) if errs else None,
            "base_error": sum(base_errs) / len(base_errs) if base_errs else None}


def _closed(store: EstimateStore, daily_close: pd.DataFrame, now: pd.Timestamp):
    """A lezárt, nyitás előtt mentett becslések, legfrissebb elöl:
    (nap, becslés, aznapi záró-változások tickerenként)."""
    now = now.tz_convert(NY)
    close = daily_close.copy()
    idx = pd.DatetimeIndex(close.index)
    close.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    rets = close.pct_change(fill_method=None)
    for day in reversed(store.days()):
        d = pd.Timestamp(day)
        if d not in rets.index or now < d.tz_localize(NY) + pd.Timedelta(CLOSE_TIME + ":00"):
            continue   # nincs adat, vagy még nem zárt
        est = store.load(day)
        if est and est.get("before_open"):
            yield day, est, rets.loc[d]


def learn(store: EstimateStore, daily_close: pd.DataFrame, now: pd.Timestamp,
          settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Súlyok a következő becsléshez, csak a `now` előtt már lezárt napokból.

    Minden részvény minden lezárt napja egy pont: valós záró-változás ~
    b * nyitás előtti mozgás + k * napi vol * hangulat-z. A kapott b, k csak
    n / (n + learn_prior_days) arányban mozdul el az alapértéktől, és
    korlátok közt marad (b: 0..1,5; k: 0..2 x alap)."""
    st = {**DEFAULTS, **(settings or {})}
    base = {"pre_weight": float(st["pre_weight"]), "sent_weight": float(st["sent_weight"])}
    X, y, days = [], [], []
    for day, est, r in _closed(store, daily_close, now):
        if len(days) >= st["learn_window"]:
            break
        before = len(y)
        for e in est.get("all", []):
            vol_d = _f(e.get("vol_d"))
            if math.isnan(vol_d):  # régebbi mentés: a sávból
                vol_d = (_f(e.get("hi")) - _f(e.get("lo"))) / (2 * st["band_width"])
            a = _f(r.get(e["ticker"]))
            if math.isnan(a) or math.isnan(vol_d):
                continue
            X.append([_f(e.get("pre")), vol_d * _f(e.get("z"))])
            y.append(a)
        if len(y) > before:
            days.append(day)
    out = {**base, "days": len(days), "base": base}
    if len(days) < st["learn_min_days"]:
        return out
    b, k = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]
    s = len(days) / (len(days) + st["learn_prior_days"])
    out["pre_weight"] = float(np.clip(base["pre_weight"] + s * (b - base["pre_weight"]), 0.0, 1.5))
    out["sent_weight"] = float(np.clip(base["sent_weight"] + s * (k - base["sent_weight"]),
                                       0.0, 2 * base["sent_weight"]))
    return out
