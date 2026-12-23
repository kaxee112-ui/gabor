"""Böngészős felület indítása: python -m tozsde.dashboard [--open] [--port 8765]

Felhőben (GitHub, gép nélkül): python -m tozsde.dashboard --felho
elkészíti a becslést a felho/ mappába (felho/BECSLES.md: tabletről nézhető).

Tájékoztató eszköz: az ajánlás döntéstámogatás, nem garancia.
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from .estimates import EstimateStore, advice, has_pre, is_trading_day, picks, record_text, target_session
from .server import CLOUD_DIR, NY, Dashboard, serve


def pct(x) -> str:
    return "–" if x is None or x != x else f"{x * 100:+.1f}%".replace(".", ",")


def write_md(est: dict, own: list[str], n_picks: int = 3) -> None:
    t = pd.Timestamp(est["created_at"]).tz_convert("Europe/Budapest")
    head = ["| Részvény | Jelzés | Becslés | Sáv | Indoklás |", "|---|---|---|---|---|"]

    def row(e):
        name = e["ticker"] + (" (saját)" if e["own"] else "")
        return f"| {name} | {advice(e)} | {pct(e['center'])} | {pct(e['lo'])} … {pct(e['hi'])} | {e['reason']} |"

    lines = [f"# Becslés: {est['target_date']}", "",
             f"Készült: {t:%Y-%m-%d %H:%M} (budapesti idő), "
             + ("nyitás előtt." if est["before_open"] else "KÉSŐI: nyitás után, nem számít a találati arányba."),
             "Nyitás előtti mozgás: " + ("benne van." if has_pre(est) else "még nincs benne."),
             "", "Tájékoztató ajánlás, nem garancia. Változás a nyitóárhoz képest zárásig.",
             "", f"## Ajánlás: a {n_picks} legerősebb jelzés (heti 2-3 kötéshez)", *head,
             *map(row, picks(est["all"], n_picks)),
             "", record_text(est.get("record")),
             "", "## Várható nyertesek", *head, *map(row, est["winners"]),
             "", "## Várható vesztesek", *head, *map(row, est["losers"]),
             "", "## Saját részvények", *head, *(row(e) for e in est["all"] if e["ticker"] in own),
             "", f"Tartás (nincs jelzés): {len(est['no_signal'])} részvény.", ""]
    (CLOUD_DIR.parent / "BECSLES.md").write_text("\n".join(lines), encoding="utf-8")


def cloud() -> int:
    now = pd.Timestamp.now(tz=NY)
    if not is_trading_day(now.normalize()):
        return 0
    app = Dashboard()
    app.store = EstimateStore(CLOUD_DIR)   # a tanulás is a felhőben mentett napokból
    day = f"{target_session(now):%Y-%m-%d}"
    old = app.store.load(day)
    if app.outdated(old, now):
        app._build(now)
        est = app.store.load(day)
        if app.status["state"] == "hiba" or est["summary"]["tickers"] < len(app.tickers) / 2:
            print("A becslés nem sikerült:", app.status["message"] or "kevés részvényhez jött adat")
            if old is None:
                app.store.path(day).unlink(missing_ok=True)
            return 1
    write_md(app.store.load(day), app.own, int((app.dash.get("estimate") or {}).get("picks", 3)))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Tőzsde felület a böngészőben (helyi gépen).")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true", help="megnyitja a böngészőben")
    p.add_argument("--felho", action="store_true", help="csak a becslés a felho/ mappába (GitHub), majd kilép")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    if args.felho:
        return cloud()
    serve(args.port, args.open)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
