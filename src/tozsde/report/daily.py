"""Napi döntéstámogató jelentés: tickerenként hírhangulat, trend, kockázat, stop-szintek.

Nem vételi / eladási jelzés. A backtest szerint a hírhangulat önmagában nem
adott kereskedési előnyt (lásd `report.backtest_note` a configban); a jelentés
arra való, hogy reggel egy pillantással lásd, hol történt valami szokatlan,
és hová érdemes közelebbről ránézni.

Időzítés (look-ahead nélkül):
    * Árfolyam: a legutolsó LEZÁRT kereskedési nap (16:00 New York).
    * Hangulat: ugyanaz a napi összesítés, mint a backtestben (15:30-as döntési
      idő, `min_news_lag`), így a számok összevethetők a múltbeli próbával.
    * "Friss hírek": a legutolsó döntési idő óta a jelentés pillanatáig
      megjelent hírek (az éjszakai hírek). Ez sem jövőbeli adat: a futás
      pillanatában már mind publikus.
"""
from __future__ import annotations

import html
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .indicators import CANDLES, _price, breakout_frame, candle_patterns, price_indicators

DEFAULTS: dict[str, Any] = {
    "news_days": 150,          # ennyi naptári nap hír kell a hangulat z-pontszámához
    "price_days": 420,         # ennyi naptári nap ár (200 napos átlag + 1 év volatilitás)
    "sentiment_z_high": 1.0,   # e fölött "szokatlanul pozitív"
    "sentiment_z_low": -1.0,   # e alatt "szokatlanul negatív"
    "change_days": 5,          # a hangulat változását ennyi kereskedési nappal korábbihoz méri
    "min_fresh_news": 5,       # ennél kevesebb friss hírből nem minősít
    "headlines": 2,            # ennyi legpozitívabb és legnegatívabb címet mutat
    "sma_short": 50,
    "sma_long": 200,
    "vol_window": 21,
    "atr_window": 14,
    "atr_mult": 2.0,
    "high_vol_ratio": 1.5,
    "low_vol_ratio": 0.75,
    "drawdown_warn": 0.20,     # ennyivel az 52 hetes csúcs alatt: figyelmeztetés
    "local_timezone": "Europe/Budapest",
    "backtest_note": [],
    # kitörés-gyanú (report.indicators.breakout_frame), tájékoztató
    "breakout": {"window": 20, "squeeze_lookback": 126, "squeeze_pct": 0.2,
                 "near_high": 0.03, "volume_mult": 1.5},
}


def report_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    return {**DEFAULTS, **(cfg.get("report") or {})}


@dataclass
class TickerReport:
    ticker: str
    price: dict[str, Any]
    sentiment: dict[str, Any]
    headlines: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    past: dict[str, Any] | None = None
    error: str | None = None
    own: bool = False   # Gábor saját részvénye (data.own_tickers)
    new: bool = False   # friss tőzsdei bevezetés (data.new_tickers)
    breakout: str | None = None   # kitörés-gyanú indoklása, ha fennáll
    candles: str | None = None    # az utolsó lezárt nap gyertyaalakzatai, tájékoztató


def sentiment_label(z: float, hi: float, lo: float) -> str:
    if z is None or (isinstance(z, float) and math.isnan(z)):
        return "nincs elég adat"
    if z >= hi:
        return "szokatlanul pozitív"
    if z <= lo:
        return "szokatlanul negatív"
    return "a szokásos körül"


def _f(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def sentiment_summary(feat: pd.DataFrame, scored: pd.DataFrame, strategy, now: pd.Timestamp,
                      rs: dict[str, Any], min_news_lag: str = "1min") -> dict[str, Any]:
    """A hangulat állapota a legutolsó lezárt napon + a friss (azóta megjelent) hírek."""
    z = strategy.zscore(feat)
    ok = strategy.reliable(feat)
    k = int(rs["change_days"])
    last = feat.iloc[-1]
    out: dict[str, Any] = {
        "z": _f(z.iloc[-1]),
        "z_prev": _f(z.iloc[-1 - k]) if len(z) > k else math.nan,
        "news_count": _f(last.get("news_count")),
        "news_baseline": _f(last.get("news_baseline")),
        "reliable": bool(ok.iloc[-1]),
        "capped": bool(last.get("news_capped", False)),
    }
    out["z_change"] = out["z"] - out["z_prev"]
    out["label"] = sentiment_label(out["z"], rs["sentiment_z_high"], rs["sentiment_z_low"])

    # friss hírek: a legutolsó döntési idő után, de a futás pillanata előtt
    lag = pd.Timedelta(min_news_lag)
    dec = feat["decision_time"].iloc[-1]
    avail = scored["published_at"] + lag
    fresh = scored[(avail > dec) & (avail <= now)]
    out["fresh_count"] = int(len(fresh))
    out["fresh_since"] = dec
    fm = float(fresh["sentiment"].mean()) if len(fresh) else math.nan
    out["fresh_mean"] = fm
    hist = feat["sentiment_mean"].dropna().iloc[-int(strategy.lookback):]
    if len(fresh) >= int(rs["min_fresh_news"]) and len(hist) >= 5 and hist.std() > 0:
        out["fresh_z"] = (fm - hist.mean()) / hist.std()
    else:
        out["fresh_z"] = math.nan
    out["fresh_label"] = (sentiment_label(out["fresh_z"], rs["sentiment_z_high"],
                                          rs["sentiment_z_low"])
                          if len(fresh) >= int(rs["min_fresh_news"]) else "kevés friss hír")
    return out


def pick_headlines(scored: pd.DataFrame, since: pd.Timestamp, now: pd.Timestamp,
                   n: int = 2) -> dict[str, list[dict[str, Any]]]:
    """A `since` óta megjelent hírek közül a legpozitívabb és legnegatívabb `n` cím."""
    win = scored[(scored["published_at"] > since) & (scored["published_at"] <= now)]
    win = win.dropna(subset=["sentiment"])
    win = win[win["headline"].astype(str).str.strip() != ""]
    win = win.drop_duplicates("headline")

    def rows(df: pd.DataFrame) -> list[dict[str, Any]]:
        return [{"time": r.published_at, "headline": str(r.headline), "source": str(r.source),
                 "url": str(r.url), "score": float(r.sentiment)} for r in df.itertuples()]

    pos = win[win["sentiment"] > 0].nlargest(n, "sentiment")
    neg = win[win["sentiment"] < 0].nsmallest(n, "sentiment")
    return {"pos": rows(pos), "neg": rows(neg)}


def build_flags(price: dict[str, Any], sent: dict[str, Any], rs: dict[str, Any]) -> list[str]:
    """Rövid, emberi nyelvű "figyelendő" pontok. Nem utasítások."""
    f: list[str] = []
    if sent["label"] == "szokatlanul negatív":
        f.append("a hírhangulat szokatlanul negatív")
    if sent.get("fresh_label") == "szokatlanul negatív":
        f.append("az éjszakai hírek szokatlanul negatívak")
    if not sent["reliable"]:
        if sent.get("capped"):
            f.append("egy napra nagyon sok hír jött, a forrás levághatta, a hangulat most nem megbízható")
        else:
            f.append("kevés vagy hiányos hír, a hangulat most nem megbízható")
    if price["vol_level"] == "magas":
        f.append("a napi ármozgások a szokásosnál jóval nagyobbak")
    if price["trend"] == "csökkenő":
        f.append("csökkenő trend (az ár az 50 és a 200 napos átlag alatt)")
    if _f(price.get("from_high")) <= -float(rs["drawdown_warn"]):
        f.append(f"{-price['from_high']:.0%}-kal az egyéves csúcs alatt")
    daily_vol = _f(price.get("vol")) / math.sqrt(252)
    if not math.isnan(daily_vol) and abs(_f(price.get("chg_1d"))) >= 2.5 * daily_vol > 0:
        f.append(f"tegnap szokatlanul nagy mozgás ({price['chg_1d']:+.1%})")
    return f


def breakout_reason(prices: pd.DataFrame, sent: dict[str, Any], rs: dict[str, Any]) -> str | None:
    """Ha a legutolsó lezárt napon kitörés-gyanú áll fenn: mellette / ellene indoklás."""
    b = breakout_frame(prices, **rs["breakout"]).iloc[-1]
    if not b["signal"]:
        return None
    gap = _price(prices).iloc[-1] / b["res"] - 1
    pro = ["szűkülő ársáv", "a 20 napos csúcs fölött" if gap > 0 else
           f"{-gap:.1%}-kal a 20 napos csúcs alatt".replace(".", ",")]
    con = []
    if b["vol_up"]:
        pro.append("megugró forgalom")
    else:
        con.append("nincs megugró forgalom")
    z = _f(sent.get("z"))
    if z >= rs["sentiment_z_high"]:
        pro.append("pozitív hírhangulat")
    elif z <= rs["sentiment_z_low"]:
        con.append("negatív hírhangulat")
    return f"Mellette: {', '.join(pro)} · Ellene: {', '.join(con) or '–'}"


def candle_text(prices: pd.DataFrame) -> str | None:
    last = candle_patterns(prices).iloc[-1]
    names = [f"{k} {'↑' if CANDLES[k] > 0 else '↓'}" for k in CANDLES if last[k]]
    return ", ".join(names) or None


def build_ticker_report(ticker: str, prices: pd.DataFrame, feat: pd.DataFrame,
                        scored: pd.DataFrame, strategy, now: pd.Timestamp,
                        cfg: dict[str, Any], past: dict[str, Any] | None = None) -> TickerReport:
    rs = report_settings(cfg)
    risk = cfg.get("risk", {})
    price = price_indicators(
        prices, sma_short=int(rs["sma_short"]), sma_long=int(rs["sma_long"]),
        vol_window=int(rs["vol_window"]), atr_window=int(rs["atr_window"]),
        atr_mult=float(rs["atr_mult"]), stop_loss_pct=risk.get("stop_loss_pct", 0.05),
        high_vol_ratio=float(rs["high_vol_ratio"]), low_vol_ratio=float(rs["low_vol_ratio"]),
        periods_per_year=int(cfg.get("metrics", {}).get("periods_per_year", 252)))
    lag = cfg.get("nlp", {}).get("min_news_lag", "1min")
    sent = sentiment_summary(feat, scored, strategy, now, rs, lag)
    since = feat["decision_time"].iloc[-2] if len(feat) > 1 else feat["decision_time"].iloc[-1]
    heads = pick_headlines(scored, since, now, int(rs["headlines"]))
    return TickerReport(ticker, price, sent, heads, build_flags(price, sent, rs), past,
                        breakout=breakout_reason(prices, sent, rs), candles=candle_text(prices))


def order_reports(reports: list[TickerReport]) -> list[TickerReport]:
    """Saját részvények elöl (eredeti sorrendben), utána a többi a figyelendő
    pontok száma szerint csökkenően, a hibásak a végén."""
    own = [r for r in reports if r.own]
    rest = [r for r in reports if not r.own]
    rest.sort(key=lambda r: (r.error is not None, -len(r.flags)))
    return own + rest


def load_past_results(path) -> dict[str, dict[str, Any]]:
    """A backtest tickerenkénti eredménye (backtest_per_ticker_<modell>.csv), ha van."""
    try:
        df = pd.read_csv(path, index_col="ticker")
    except (FileNotFoundError, ValueError, KeyError):
        return {}
    out = {}
    for t, r in df.iterrows():
        out[str(t).upper()] = {
            "sent_return": _f(r.get("Hír-hangulat|total_return")),
            "long_return": _f(r.get("Mindig long|total_return")),
            "sent_sharpe": _f(r.get("Hír-hangulat|sharpe")),
            "long_sharpe": _f(r.get("Mindig long|sharpe")),
        }
    return out


# -- megjelenítés ---------------------------------------------------------------

def _pct(x: Any, signed: bool = True, digits: int = 1) -> str:
    v = _f(x)
    if math.isnan(v):
        return "-"
    return f"{v:+.{digits}%}" if signed else f"{v:.{digits}%}"


def _num(x: Any, digits: int = 2) -> str:
    v = _f(x)
    return "-" if math.isnan(v) else f"{v:,.{digits}f}".replace(",", " ")


def _z_text(s: dict[str, Any]) -> str:
    z, dz = s["z"], s["z_change"]
    if math.isnan(_f(z)):
        return s["label"]
    arrow = "" if math.isnan(_f(dz)) else (" ↑" if dz > 0.5 else " ↓" if dz < -0.5 else " →")
    return f"{s['label']} (z = {z:+.1f}{arrow})"


def _fresh_text(s: dict[str, Any]) -> str:
    n = s["fresh_count"]
    if n == 0:
        return "nincs"
    if s["fresh_label"] == "kevés friss hír":
        return f"{n} db (kevés a minősítéshez)"
    return f"{n} db, {s['fresh_label']}"


def _advice(header: dict[str, Any]):
    """(ticker -> jelzés sor, kiemeltek, beválás szöveg) a becslésből; becslés nélkül üres."""
    from ..dashboard.estimates import advice, picks, record_text
    est = header.get("advice")
    if not est:
        return {}, [], ""
    rows = {e["ticker"]: dict(e, advice=advice(e)) for e in est.get("all", [])}
    return rows, picks(list(rows.values()), header.get("picks", 3)), record_text(est.get("record"))


def render_text(reports: list[TickerReport], header: dict[str, Any]) -> str:
    adv, top, rec = _advice(header)
    L = [f"NAPI DÖNTÉSTÁMOGATÓ JELENTÉS – {header['generated']}",
         f"Árfolyam: a {header['price_date']} zárásig | hangulatmodell: {header['model']}",
         "", "FONTOS: az ajánlás tájékoztató, nem garancia."]
    L += [f"  {x}" for x in header["note"]]
    if top:
        L += ["", f"AJÁNLÁS ({header['advice']['target_date']}, a legerősebb {len(top)} jelzés):"]
        L += [f"  {e['ticker']}: {e['advice']} ({_pct(e['center'])}) – {e['reason']}" for e in top]
        L.append(f"  {rec}")
    L.append("")
    for r in reports:
        if r.error:
            L.append(f"■ {r.ticker}{' [SAJÁT]' if r.own else ''}{' [FRISS]' if r.new else ''}: HIBA, kimaradt ({r.error})")
            L.append("")
            continue
        p, s = r.price, r.sentiment
        tag = (" [SAJÁT]" if r.own else "") + (" [FRISS]" if r.new else "") + \
            (" [KITÖRÉS?]" if r.breakout else "")
        L.append(f"■ {r.ticker}{tag}  {_num(p['close'])} USD  (1 nap {_pct(p['chg_1d'])}, "
                 f"1 hét {_pct(p['chg_1w'])}, 1 hónap {_pct(p['chg_1m'])})")
        if r.ticker in adv:
            L.append(f"  Jelzés: {adv[r.ticker]['advice']} – {adv[r.ticker]['reason']}")
        L.append(f"  Hírhangulat: {_z_text(s)} | hírek: {_num(s['news_count'], 0)} "
                 f"(szokásos {_num(s['news_baseline'], 0)}), "
                 f"{'megbízható' if s['reliable'] else 'NEM megbízható'}")
        L.append(f"  Friss hírek az utolsó nap 15:30-a (NY) óta: {_fresh_text(s)}")
        L.append(f"  Trend: {p['trend']} | volatilitás: {_pct(p['vol'], False, 0)}/év "
                 f"({p['vol_level']}) | egyéves csúcstól: {_pct(p['from_high'])}")
        L.append(f"  Stop-szintek a mai árhoz: -{header['stop_pct']:.0%} → {_num(p['stop_pct_level'])} | "
                 f"{header['atr_mult']:g}×ATR → {_num(p['stop_atr_level'])} "
                 f"(-{_pct(p['stop_atr_pct'], False)})")
        if r.past:
            L.append(f"  Múltbeli próba ezen a részvényen: hangulat-szabály "
                     f"{_pct(r.past['sent_return'])}, mindig long {_pct(r.past['long_return'])}")
        for h in r.headlines.get("neg", []):
            L.append(f"    − {h['headline'][:110]} ({h['source']})")
        for h in r.headlines.get("pos", []):
            L.append(f"    + {h['headline'][:110]} ({h['source']})")
        if r.breakout:
            L.append(f"  Kitörés-gyanú: {r.breakout}")
        if r.candles:
            L.append(f"  Gyertyaalakzat (tájékoztató): {r.candles}")
        if r.flags:
            L.append("  Figyelendő: " + "; ".join(r.flags))
        L.append("")
    return "\n".join(L)


CSS = """
:root{--bg:#f6f7f9;--card:#fff;--text:#1d2330;--muted:#5b6472;--line:#e2e5ea;
--pos:#1a7f47;--neg:#b42318;--warn:#9a5b00;--warnbg:#fff4e0;--accent:#2b5cab}
@media (prefers-color-scheme: dark){:root{--bg:#14171c;--card:#1c2027;--text:#e6e8eb;
--muted:#9aa3ad;--line:#2c323b;--pos:#4cc38a;--neg:#ff7b72;--warn:#f0b35a;--warnbg:#33281a;
--accent:#7aa7ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:20px 16px 48px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:18px;margin:0}
.sub{color:var(--muted);margin:0 0 16px}
.note{background:var(--warnbg);border:1px solid var(--line);border-radius:10px;
padding:12px 16px;margin:0 0 20px}.note b{color:var(--warn)}.note ul{margin:6px 0 0 18px;padding:0}
.tablewrap{overflow-x:auto;margin:0 0 24px;border:1px solid var(--line);border-radius:10px;
background:var(--card)}table{border-collapse:collapse;width:100%;min-width:760px}
th,td{padding:8px 10px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:13px;color:var(--muted);font-weight:600}tr:last-child td{border-bottom:0}
.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.pos{color:var(--pos)}.neg{color:var(--neg)}.warn{color:var(--warn)}.muted{color:var(--muted)}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card .top{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.card dl{display:grid;grid-template-columns:auto 1fr;gap:2px 12px;margin:10px 0}
.card dt{color:var(--muted)}.card dd{margin:0}
.own{display:inline-block;font-size:12px;font-weight:600;padding:1px 7px;border-radius:999px;
background:var(--accent);color:var(--card);margin-left:6px;vertical-align:middle}
tr.ownrow td{background:color-mix(in srgb,var(--accent) 8%,transparent)}
.card.owncard{border:2px solid var(--accent)}
.new{display:inline-block;font-size:12px;font-weight:600;padding:0 6px;border-radius:999px;
border:1px solid var(--warn);color:var(--warn);margin-left:6px;vertical-align:middle}
.brk{display:inline-block;font-size:12px;font-weight:600;padding:0 6px;border-radius:999px;
border:1px solid var(--pos);color:var(--pos);margin-left:6px;vertical-align:middle}
.buy{color:var(--pos);font-weight:600}.sell{color:var(--neg);font-weight:600}
.flags{margin:8px 0 0;padding:8px 10px;background:var(--warnbg);border-radius:8px;color:var(--warn)}
.heads{margin:8px 0 0;padding:0;list-style:none;font-size:14px}.heads li{margin:3px 0}
.heads a{color:inherit}
footer{margin-top:24px;color:var(--muted);font-size:13px}
"""


def _cls(x: Any) -> str:
    v = _f(x)
    return "" if math.isnan(v) or v == 0 else ("pos" if v > 0 else "neg")


def _sent_cls(label: str) -> str:
    return {"szokatlanul pozitív": "pos", "szokatlanul negatív": "neg"}.get(label, "")


def _adv_html(a: dict[str, Any] | None) -> str:
    if not a:
        return "–"
    c = {"vétel ajánlott": "buy", "eladás ajánlott": "sell"}.get(a["advice"], "muted")
    return f"<span class='{c}'>{html.escape(a['advice'])}</span>"


def render_html(reports: list[TickerReport], header: dict[str, Any]) -> str:
    e = html.escape
    adv, top, rec = _advice(header)
    rows, cards = [], []
    for r in reports:
        badge = ("<span class='own'>saját</span>" if r.own else "") + \
            ("<span class='new'>friss</span>" if r.new else "") + \
            ("<span class='brk'>kitörés?</span>" if r.breakout else "")
        trc = " class='ownrow'" if r.own else ""
        if r.error:
            rows.append(f"<tr{trc}><td><b>{e(r.ticker)}</b>{badge}</td><td colspan='9' class='neg'>"
                        f"Hiba, kimaradt: {e(r.error)}</td></tr>")
            continue
        p, s = r.price, r.sentiment
        rel = "" if s["reliable"] else " <span class='warn'>(nem megbízható)</span>"
        rows.append(
            f"<tr{trc}><td><b>{e(r.ticker)}</b>{badge}</td><td class='num'>{_num(p['close'])}</td>"
            f"<td class='num {_cls(p['chg_1d'])}'>{_pct(p['chg_1d'])}</td>"
            f"<td class='num {_cls(p['chg_1m'])}'>{_pct(p['chg_1m'])}</td>"
            f"<td>{e(p['trend'])}</td><td>{e(p['vol_level'])}</td>"
            f"<td class='{_sent_cls(s['label'])}'>{e(_z_text(s))}{rel}</td>"
            f"<td class='{_sent_cls(s['fresh_label'])}'>{e(_fresh_text(s))}</td>"
            f"<td>{len(r.flags) or '–'}</td><td title='{e(adv.get(r.ticker, {}).get('reason', ''))}'>"
            f"{_adv_html(adv.get(r.ticker))}</td></tr>")

        heads = "".join(
            f"<li><span class='{cls}'>{sign}</span> "
            f"<a href='{e(h['url'])}' target='_blank' rel='noopener'>{e(h['headline'])}</a> "
            f"<span class='muted'>({e(h['source'])})</span></li>"
            for key, sign, cls in (("neg", "−", "neg"), ("pos", "+", "pos"))
            for h in r.headlines.get(key, []))
        past = ""
        if r.past:
            past = (f"<dt>Múltbeli próba</dt><dd>hangulat-szabály {_pct(r.past['sent_return'])}, "
                    f"mindig long {_pct(r.past['long_return'])}</dd>")
        flags = ("<div class='flags'>Figyelendő: " + e("; ".join(r.flags)) + "</div>") if r.flags else ""
        cards.append(f"""
<section class="card{' owncard' if r.own else ''}"><div class="top"><h2>{e(r.ticker)}{badge}</h2>
<span class="num">{_num(p['close'])} USD <span class="{_cls(p['chg_1d'])}">{_pct(p['chg_1d'])}</span></span></div>
<dl>
{f"<dt>Jelzés</dt><dd>{_adv_html(adv[r.ticker])} · {e(adv[r.ticker]['reason'])}</dd>" if r.ticker in adv else ""}
<dt>Hírhangulat</dt><dd class="{_sent_cls(s['label'])}">{e(_z_text(s))}</dd>
<dt>Hírek (utolsó nap)</dt><dd>{_num(s['news_count'], 0)} db (szokásos {_num(s['news_baseline'], 0)}),
 {'megbízható' if s['reliable'] else '<span class="warn">nem megbízható</span>'}</dd>
<dt>Friss hírek</dt><dd class="{_sent_cls(s['fresh_label'])}">{e(_fresh_text(s))}</dd>
<dt>Trend</dt><dd>{e(p['trend'])} (1 hét {_pct(p['chg_1w'])}, 1 hónap {_pct(p['chg_1m'])})</dd>
<dt>Volatilitás</dt><dd>{_pct(p['vol'], False, 0)}/év, {e(p['vol_level'])}
 (szokásos {_pct(p['vol_typical'], False, 0)})</dd>
<dt>Egyéves csúcstól</dt><dd class="{_cls(p['from_high'])}">{_pct(p['from_high'])}</dd>
<dt>Stop-szintek</dt><dd>-{header['stop_pct']:.0%}: <b>{_num(p['stop_pct_level'])}</b> ·
 {header['atr_mult']:g}×ATR: <b>{_num(p['stop_atr_level'])}</b> (-{_pct(p['stop_atr_pct'], False)})</dd>
{past}
{f"<dt>Kitörés-gyanú</dt><dd>{e(r.breakout)}</dd>" if r.breakout else ""}
{f"<dt>Gyertyaalakzat</dt><dd>{e(r.candles)} (tájékoztató)</dd>" if r.candles else ""}
</dl>{flags}<ul class="heads">{heads}</ul></section>""")

    note = "".join(f"<li>{e(x)}</li>" for x in header["note"])
    pick = ""
    if top:
        trs = "".join(f"<tr><td><b>{e(x['ticker'])}</b>{'<span class=own>saját</span>' if x['own'] else ''}</td>"
                      f"<td>{_adv_html(x)}</td><td class='num {_cls(x['center'])}'>{_pct(x['center'])}</td>"
                      f"<td>{e(x['reason'])}</td></tr>" for x in top)
        pick = (f"<h2>Ajánlás {e(header['advice']['target_date'])}: a legerősebb {len(top)} jelzés</h2>"
                f"<p class='sub'>Heti 2-3 kötéshez. Eladás csak saját részvényre. {e(rec)}</p>"
                f"<div class='tablewrap'><table><thead><tr><th>Részvény</th><th>Jelzés</th>"
                f"<th class='num'>Becslés</th><th>Indoklás</th></tr></thead><tbody>{trs}</tbody></table></div>")
    return f"""<!doctype html>
<html lang="hu"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Napi jelentés {e(header['date'])}</title><style>{CSS}</style></head>
<body><main>
<h1>Napi döntéstámogató jelentés</h1>
<p class="sub">Készült: {e(header['generated'])} · Árfolyam: a {e(header['price_date'])} zárásig ·
Hangulatmodell: {e(header['model'])}</p>
<div class="note"><b>Az ajánlás tájékoztató, nem garancia.</b><ul>{note}</ul></div>
{pick}
<div class="tablewrap"><table>
<thead><tr><th>Részvény</th><th class="num">Ár (USD)</th><th class="num">1 nap</th>
<th class="num">1 hónap</th><th>Trend</th><th>Volatilitás</th><th>Hírhangulat (utolsó nap)</th>
<th>Friss hírek (éjszaka)</th><th>Figyelendő</th><th>Jelzés</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<div class="cards">{''.join(cards)}</div>
<footer>
<p><b>Hogyan olvasd:</b> a hírhangulat z-értéke azt mutatja, mennyire tér el a részvény
saját elmúlt {header['lookback']} napjától (0 = szokásos, +1 / −1 = szokatlanul pozitív / negatív);
a nyíl az elmúlt {header['change_days']} nap változása. A „friss hírek” az utolsó kereskedési nap 15:30-a (New York)
óta megjelent hírek, a reggeli futásnál ezek az éjszakai hírek. A trend az 50 és 200 napos átlaghoz méri az árat. A stop-szintek
tájékoztatók: a mai záróárhoz számolt {header['stop_pct']:.0%}-os és a volatilitáshoz igazított
({header['atr_mult']:g}×ATR) szint. Ha a hírek száma kevés, a hangulat nem megbízható.
A „kitörés?” címke: az ársáv az elmúlt fél évhez képest szűk, és az ár a 20 napos csúcs közelében
van. Gyakran hamis jelzés, a nagy mozgás iránya sem biztos. A próba (80 részvény, 2018 óta,
költségekkel) szerint a jelölés után 10 nappal átlagosan nem volt jobb a hozam, mint egy véletlen napon
(+0,2% vs +0,6%).</p>
<p>Adatforrás: árfolyam yfinance, hírek {e(header['news_source'])}. A múltbeli eredmény nem garancia
a jövőre.</p></footer>
</main></body></html>"""
