"""Helyi webszerver a böngészős felülethez (csak a saját gépen: 127.0.0.1).

Csak a Python standard könyvtárát használja, nincs külön telepítés.
Végpontok:
    /                      a felület (static/index.html)
    /api/overview          esők / emelkedők, becslés a valósággal, találati arány
    /api/chart?t=&tf=      grafikon adatai (t: SPX vagy ticker, tf: 1m 1D 1W 1M 6M 1Y)
    /api/own               saját részvény hozzáadása / eltávolítása (POST: t, add)
    /api/buy               saját részvény vétele (POST: t, date, price, qty; ár nélkül törli)
    /api/fund              a CIB-nél vett befektetési alap (BAMOSZ árfolyam)
    /jelentes              a legutóbbi napi jelentés (a becsléssel együtt készül)
"""
from __future__ import annotations

import json
import math
import re
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pandas as pd

from ..config import PROJECT_ROOT, load_config, new_tickers, own_tickers
from . import fund, live
from .estimates import (EstimateStore, advice, advice_record, compare, has_pre, hit_rate, is_trading_day, learn,
                        make_estimates, outdated, picks, record_text, session_open, target_session)

STATIC = Path(__file__).parent / "static"
NY = live.NY


def _clean(x: Any) -> Any:
    """JSON-barát: NaN -> None."""
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def trade_cost(cfg: dict[str, Any]) -> float:
    """Egy oda-vissza kötés költsége törtként (jutalék és csúszás két oldalon + spread)."""
    b = cfg.get("backtest") or {}
    return (2 * b.get("commission_bps", 5) + b.get("spread_bps", 5) + 2 * b.get("slippage_bps", 5)) / 1e4


def huf(chg: float | None, cost: float, amount: float = 100_000) -> float | None:
    """Napi nyereség Ft-ban, ha az előző záráskor `amount` Ft-nak megfelelő dollárért
    vett volna (a költséggel; a dollár árfolyam napi változását nem számolja)."""
    return None if chg is None else amount * (chg - cost)


def buy_result(buy: dict | None, price: float | None) -> dict | None:
    """A vétel a mostani árral: nyereség törtként és (ha van darabszám) dollárban, díjak nélkül."""
    if not buy or price is None:
        return buy
    d = price - buy["price"]
    return {**buy, "pct": d / buy["price"], "gain": d * buy["qty"] if buy["qty"] else None}


CLOUD_DIR = PROJECT_ROOT / "felho" / "becslesek"


class Dashboard:
    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = cfg or load_config()
        d = self.cfg["data"]
        cache = Path(d.get("cache_dir", "data_cache"))
        cache = cache if cache.is_absolute() else PROJECT_ROOT / cache
        self.store = EstimateStore(cache / "becslesek")
        self.info_path = cache / "ceg_adatok.json"
        self.cache = cache
        # a felületen szerkesztett saját részvények; amíg nincs ilyen fájl, a config listája él
        self.own_path = cache / "sajat_reszvenyek.json"
        self._set_own(json.loads(self.own_path.read_text(encoding="utf-8")) if self.own_path.exists()
                      else own_tickers(self.cfg))
        # vételek: {jel: {date, price, qty}}, magánadat, csak a gépen
        self.buys_path = self.cache / "sajat_vetelek.json"
        self.buys = json.loads(self.buys_path.read_text(encoding="utf-8")) if self.buys_path.exists() else {}
        # a felhőben (GitHub) készült becslések: csak ahol a gépen még nincs (az első mentés marad)
        cloud = EstimateStore(CLOUD_DIR)
        for day in cloud.days():
            if est := cloud.load(day):
                self.store.save_first(est)
        self.dash = self.cfg.get("dashboard") or {}
        self.local_tz = (self.cfg.get("report") or {}).get("local_timezone", "Europe/Budapest")
        self.status = {"state": "nincs", "message": ""}
        self.info: dict[str, dict] = {}   # név, ágazat, piaci érték (háttérben töltődik)
        self._lock = threading.Lock()
        self._tried = None   # ne induljon újra percenként, ha nem sikerült frissíteni

    # ---------- saját részvények ----------
    def _set_own(self, own: list[str]) -> None:
        d = self.cfg["data"]
        d["own_tickers"] = self.own = own   # a jelentés is a configból olvassa
        self.tickers = list(dict.fromkeys(own + [str(t).upper() for t in d["tickers"]]))

    def edit_buy(self, t: str, date: str, price, qty) -> None:
        if t not in self.own:
            raise ValueError("ez nem saját részvény")
        buy = None
        if price:
            buy = {"date": f"{pd.Timestamp(date):%Y-%m-%d}", "price": float(price), "qty": float(qty) if qty else None}
            if not (0 < buy["price"] < 1e9 and 0 < (buy["qty"] or 1) < 1e9):
                raise ValueError("az ár és a darabszám pozitív szám legyen")
            if pd.Timestamp(buy["date"]) > pd.Timestamp.now():
                raise ValueError("a vétel napja nem lehet jövőbeli")
        with self._lock:
            buys = {k: v for k, v in self.buys.items() if k != t} | ({t: buy} if buy else {})
            self.buys_path.write_text(json.dumps(buys), encoding="utf-8")
            self.buys = buys

    def edit_own(self, ticker: str, add: bool) -> list[str]:
        t = ticker.strip().upper().replace(".", "-")
        if add and t not in self.tickers and not (
                re.fullmatch(r"[A-Z][A-Z0-9-]{0,9}", t) and live.fetch_chart(t, "1M")["points"]):
            raise ValueError(f"nincs ilyen amerikai részvényjel: {t}")
        with self._lock:
            own = [x for x in self.own if x != t] + [t] * add
            self.own_path.write_text(json.dumps(own), encoding="utf-8")
            self._set_own(own)
        threading.Thread(target=self.load_info, daemon=True).start()
        return own

    # ---------- becslés ----------
    def ensure_estimate(self, now: pd.Timestamp | None = None) -> None:
        """Háttérben becslést (és napi jelentést) készít, ha a becslés hiányzik vagy elavult,
        vagy a mai jelentés még nincs meg."""
        now = now or pd.Timestamp.now(tz=NY)
        day = f"{target_session(now):%Y-%m-%d}"
        est = self.store.load(day)
        old = self.outdated(est, now)
        out = PROJECT_ROOT / (self.cfg.get("report") or {}).get("out_dir", "jelentesek")
        report = out / f"jelentes_{now.tz_convert(self.local_tz):%Y-%m-%d}.html"
        if not old and report.exists():
            return
        with self._lock:
            key = (day, old, report.name)
            if self.status["state"] == "készül" or (est is not None and key == self._tried):
                return
            self._tried = key
            self.status = {"state": "készül", "message": f"becslés készül ({day}), pár perc"}
        threading.Thread(target=self._build, args=(now,), daemon=True).start()

    def outdated(self, est, now: pd.Timestamp) -> bool:
        return outdated(est, now, (self.dash.get("estimate") or {}).get("premarket_from", "07:30"))

    def _build(self, now: pd.Timestamp) -> None:
        try:
            from ..report.__main__ import collect_reports, write_report
            reports, model, strategy, news_name = collect_reports(self.cfg, self.tickers, now)
            est = None
            try:
                est = self.store.save_first(_clean(self._estimate(reports, now)))
                self.status = {"state": "kész", "message": ""}
            finally:  # a napi jelentés akkor is elkészül, ha a becslés nem
                write_report(self.cfg, reports, model, strategy, news_name, now, advice=est)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.status = {"state": "hiba", "message": f"a becslés nem sikerült: {e}"}

    def _estimate(self, reports, now: pd.Timestamp) -> dict[str, Any]:
        pre = {}
        try:
            pre = live.premarket(live.fetch_intraday(self.tickers, prepost=True), now)
        except Exception:  # noqa: BLE001 - nyitás előtti adat nélkül is megy
            pass
        rows = [{"ticker": r.ticker, "own": r.own, "vol": r.price.get("vol"),
                 "fresh_z": r.sentiment.get("fresh_z"), "z": r.sentiment.get("z"),
                 "reliable": r.sentiment.get("reliable"), "trend": r.price.get("trend"),
                 "fresh_count": r.sentiment.get("fresh_count"), "pre": pre.get(r.ticker)}
                for r in reports if not r.error]
        st = self.dash.get("estimate") or {}
        daily, lw = None, {}
        try:  # zárás utáni tanulás: csak a már lezárt napokból
            daily = live.fetch_daily(self.tickers, "1y")
            lw = learn(self.store, daily, now, st)
        except Exception:  # noqa: BLE001 - tanulás nélkül az alapsúlyokkal megy
            pass
        est = make_estimates(rows, pd.Timestamp.now(tz=NY), {**st, **lw})
        est["learned"] = lw
        est["record"] = None if daily is None else advice_record(
            self.store, daily, now, trade_cost(self.cfg), int(st.get("picks", 3)))
        est["breakout"] = [{"ticker": r.ticker, "reason": r.breakout} for r in reports if r.breakout]
        est["candles"] = [{"ticker": r.ticker, "reason": r.candles} for r in reports if r.candles]
        return est

    def shown_estimate_day(self, now: pd.Timestamp) -> str:
        """Napközben és zárás után a mai becslés látszik (a valósággal),
        egyébként a következő kereskedési napé."""
        n = now.tz_convert(NY)
        today = n.normalize().tz_localize(None)
        if is_trading_day(n) and n >= session_open(today) and self.store.load(f"{today:%Y-%m-%d}"):
            return f"{today:%Y-%m-%d}"
        return f"{target_session(now):%Y-%m-%d}"

    def load_info(self) -> None:
        try:
            self.info = live.fetch_info(self.tickers, self.info_path)
        except Exception:  # noqa: BLE001 - nélküle üres oszlopok
            traceback.print_exc()

    # ---------- API ----------
    def overview(self, now: pd.Timestamp | None = None) -> dict[str, Any]:
        now = now or pd.Timestamp.now(tz=NY)
        self.ensure_estimate(now)
        out: dict[str, Any] = {"market": live.market_state(now),
                               "now_local": f"{now.tz_convert(self.local_tz):%Y-%m-%d %H:%M}",
                               "own": self.own, "new": new_tickers(self.cfg), "status": self.status,
                               "stop_pct": float((self.cfg.get("risk") or {}).get("stop_loss_pct") or 0.05)}
        try:
            mv = live.movers(live.fetch_intraday(self.tickers),
                             int(self.dash.get("snapshot_minutes", 5)), int(self.dash.get("movers", 6)), now)
        except Exception as e:  # noqa: BLE001
            mv = {"error": str(e), "fallers": [], "risers": [], "current": {}}
        if mv.get("session_date") and mv.get("snapshot"):
            ts = pd.Timestamp(f"{mv['session_date']} {mv['snapshot']}", tz=NY)
            mv["snapshot_local"] = f"{ts.tz_convert(self.local_tz):%H:%M}"
        out["movers"] = mv
        day = self.shown_estimate_day(now)
        est = self.store.load(day)
        all_ = [dict(e, own=e["ticker"] in self.own, advice=advice(e)) for e in (est or {}).get("all", [])]
        if est:
            actual = {}
            if mv.get("session_date") == day:
                actual = {t: v["chg"] for t, v in mv.get("current", {}).items()}
            out["estimate"] = {"target_date": day, "created_at": est.get("created_at"),
                               "before_open": est.get("before_open"), "premarket": has_pre(est),
                               "summary": est.get("summary"), "no_signal": est.get("no_signal", []),
                               "learned": est.get("learned"), "breakout": est.get("breakout", []),
                               "candles": est.get("candles", []),
                               "picks": picks(all_, int((self.dash.get("estimate") or {}).get("picks", 3))),
                               "own_advice": [e for e in all_ if e["ticker"] in self.own],
                               "record": record_text(est.get("record")),
                               "losers": compare({"losers": est.get("losers", [])}, actual),
                               "winners": compare({"winners": est.get("winners", [])}, actual)}
        else:
            out["estimate"] = {"target_date": day, "losers": [], "winners": []}
        try:
            vol = live.day_volume(live.fetch_intraday(self.tickers, field="Volume"))
        except Exception:  # noqa: BLE001
            vol = {}
        sig = {e["ticker"]: e for e in all_}
        cur, prev = mv.get("current", {}), mv.get("prev_close", {})
        cost = trade_cost(self.cfg)
        out["stocks"] = [{"ticker": t, **self.info.get(t, {}), "volume": vol.get(t),
                          "price": cur.get(t, {}).get("price", prev.get(t)), "chg": cur.get(t, {}).get("chg"),
                          "huf": huf(cur.get(t, {}).get("chg"), cost),
                          "est": {k: sig[t].get(k) for k in ("center", "lo", "hi", "signal", "advice")} if t in sig else None}
                         for t in self.tickers]
        try:
            daily = live.fetch_daily(self.tickers, "1y")  # az "összes" találati arányhoz
            out["hit"] = {"day": hit_rate(self.store, daily, now, last=True),
                          "week": hit_rate(self.store, daily, now, 7),
                          "all": hit_rate(self.store, daily, now)}
        except Exception as e:  # noqa: BLE001
            out["hit"] = {"error": str(e)}
        for r in out["stocks"]:
            r["buy"] = buy_result(self.buys.get(r["ticker"]), r["price"])
        return _clean(out)

    def chart(self, ticker: str, tf: str) -> dict[str, Any]:
        ticker = ticker.upper()
        if ticker != "SPX" and ticker not in self.tickers:
            raise ValueError("ismeretlen részvény")
        if tf not in live.TIMEFRAMES:
            raise ValueError("ismeretlen időtáv")
        return _clean(live.fetch_chart(ticker, tf))


    def fund(self) -> dict[str, Any]:
        f = dict(self.dash.get("fund") or {})
        own = PROJECT_ROOT / "config" / "sajat_alap.yaml"   # magánadat, nincs a repóban
        if own.exists():
            f.update(load_config(own) or {})
        px = fund.fetch(f["isin"], self.cache / f"alap_{f['isin']}.csv")
        return _clean({**{k: f.get(k) for k in ("name", "isin", "index", "composition", "composition_date")},
                       **fund.summary(px, f["since"], f.get("units"), f.get("invested"))})


def make_handler(app: Dashboard):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # csendes konzol
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, code: int = 200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path in ("/", "/index.html"):
                    self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
                elif u.path == "/favicon.ico":
                    self._send(200, (STATIC / "ikon.ico").read_bytes(), "image/x-icon")
                elif u.path == "/jelentes":
                    out = (app.cfg.get("report") or {}).get("out_dir", "jelentesek")
                    files = sorted((PROJECT_ROOT / out).glob("jelentes_*.html"))
                    if files:
                        self._send(200, files[-1].read_bytes(), "text/html; charset=utf-8")
                    else:
                        self._send(200, "<p>A napi jelentés még készül (pár perc), frissítsd az oldalt.</p>"
                                   .encode("utf-8"), "text/html; charset=utf-8")
                elif u.path == "/api/overview":
                    self._json(app.overview())
                elif u.path == "/api/fund":
                    self._json(app.fund())
                elif u.path == "/api/chart":
                    self._json(app.chart(q.get("t", "SPX"), q.get("tf", "1D")))
                else:
                    self._json({"error": "nincs ilyen oldal"}, 404)
            except ValueError as e:
                self._json({"error": str(e)}, 400)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self._json({"error": f"adat most nem érhető el: {e}"}, 500)

        def do_POST(self):
            # JSON fejléc nélkül elutasítva: így más weboldal nem tud ide írni
            if self.path not in ("/api/own", "/api/buy") or self.headers.get("Content-Type") != "application/json":
                return self._json({"error": "nincs ilyen oldal"}, 404)
            try:
                q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/buy":
                    app.edit_buy(str(q["t"]), q.get("date"), q.get("price"), q.get("qty"))
                    return self._json({})
                self._json({"own": app.edit_own(str(q["t"]), bool(q["add"]))})
            except ValueError as e:
                self._json({"error": str(e)}, 400)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self._json({"error": f"most nem sikerült: {e}"}, 500)

    return Handler


def serve(port: int = 8765, open_browser: bool = False, cfg: dict | None = None) -> None:
    app = Dashboard(cfg)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    url = f"http://127.0.0.1:{port}/"
    print(f"[felület] Fut: {url}  (ezt az ablakot hagyd nyitva; leállítás: Ctrl+C)")
    app.ensure_estimate()
    threading.Thread(target=app.load_info, daemon=True).start()
    if open_browser:
        import webbrowser
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("[felület] Leállítva.")
    finally:
        srv.server_close()
