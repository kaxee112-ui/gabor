"""Élő (kb. 15 perccel késleltetett, ingyenes) árfolyamadat a felülethez, yfinance-ből.

A számító függvények DataFrame-et kapnak (hálózat nélkül tesztelhetők),
a `fetch_*` függvények töltenek le, rövid ideig gyorsítótárazva.
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable

import pandas as pd

from .estimates import is_trading_day

NY = "America/New_York"
INDEX_SYMBOL = {"SPX": "^GSPC"}

# időtáv-gomb -> (yfinance period, interval)
TIMEFRAMES = {
    "1m": ("5d", "1m"),
    "1D": ("5d", "5m"),
    "1W": ("5d", "30m"),
    "1M": ("1mo", "1d"),
    "6M": ("6mo", "1d"),
    "1Y": ("1y", "1d"),
}


class TTLCache:
    def __init__(self):
        self._d: dict[Any, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key, ttl: float, fn: Callable[[], Any]):
        with self._lock:
            hit = self._d.get(key)
            if hit and time.time() - hit[0] < ttl:
                return hit[1]
        val = fn()
        with self._lock:
            self._d[key] = (time.time(), val)
        return val


CACHE = TTLCache()


def market_state(now: pd.Timestamp) -> str:
    """"nyitva" | "nyitás előtt" | "zárva" (NY idő)."""
    n = now.tz_convert(NY)
    if not is_trading_day(n):
        return "zárva"
    t = n.hour * 60 + n.minute
    if t < 9 * 60 + 30:
        return "nyitás előtt"
    if t < 16 * 60:
        return "nyitva"
    return "zárva"


def _regular(df: pd.DataFrame) -> pd.DataFrame:
    return df.between_time("09:30", "15:59")


def movers(close: pd.DataFrame, snapshot_min: int = 5, n: int = 6,
           now: pd.Timestamp | None = None) -> dict[str, Any]:
    """Esők és emelkedők a nyitás után `snapshot_min` perccel, plusz a mostani állás.

    close: 5 perces záróárak (index: tz-aware NY idő, oszlop: ticker),
    több napra, nyitás előtti / utáni sávval vagy anélkül.
    A változás az előző kereskedési nap utolsó rendes bárjához mér."""
    close = close.sort_index()
    reg = _regular(close)
    if reg.empty:
        return {"session_date": None, "fallers": [], "risers": [], "current": {}}
    dates = sorted(set(reg.index.date))
    day = dates[-1]
    prev_days = [d for d in dates if d < day]
    today = reg[reg.index.date == day]
    if not prev_days:
        return {"session_date": str(day), "fallers": [], "risers": [], "current": {}}
    prev = reg[reg.index.date == prev_days[-1]].ffill().iloc[-1]
    # az 5 perces bár időbélyege a kezdete: a 9:30-as bár zárása = 9:35-ös ár
    snap_end = pd.Timestamp(f"{day} 09:30", tz=NY) + pd.Timedelta(minutes=snapshot_min)
    snap_rows = today[today.index < snap_end]
    out: dict[str, Any] = {"session_date": str(day), "snapshot": f"{snap_end:%H:%M}"}
    if snap_rows.empty:
        out.update(fallers=[], risers=[])
    else:
        snap = snap_rows.ffill().iloc[-1]
        ch = (snap / prev - 1).dropna()
        rows = [{"ticker": t, "price": float(snap[t]), "chg": float(c)} for t, c in ch.items()]
        rows.sort(key=lambda r: r["chg"])
        out["fallers"] = [r for r in rows if r["chg"] < 0][:n]
        out["risers"] = [r for r in reversed(rows) if r["chg"] > 0][:n]
    last = today.ffill().iloc[-1]
    cur = (last / prev - 1).dropna()
    out["current"] = {t: {"price": float(last[t]), "chg": float(c)} for t, c in cur.items()}
    out["prev_close"] = {t: float(v) for t, v in prev.dropna().items()}
    out["last_time"] = f"{today.index[-1] + pd.Timedelta(minutes=5):%H:%M}"
    return out


def premarket(close_prepost: pd.DataFrame, now: pd.Timestamp) -> dict[str, float]:
    """Nyitás előtti változás tickerenként (tört), csak a mai nyitás előtt van értelme."""
    now = now.tz_convert(NY)
    if market_state(now) != "nyitás előtt" or close_prepost.empty:
        return {}
    df = close_prepost.sort_index()
    today = now.date()
    reg = _regular(df)
    prev_reg = reg[reg.index.date < today]
    pre = df[(df.index.date == today) & (df.index < pd.Timestamp(f"{today} 09:30", tz=NY))]
    if prev_reg.empty or pre.empty:
        return {}
    prev = prev_reg.ffill().iloc[-1]
    last = pre.ffill().iloc[-1]
    ch = (last / prev - 1).dropna()
    return {t: float(c) for t, c in ch.items() if not math.isnan(c)}


def _close_frame(raw: pd.DataFrame, tickers: list[str], field: str = "Close") -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        c = raw[field]
    else:
        c = raw[[field]].rename(columns={field: tickers[0]})
    idx = c.index
    if getattr(idx, "tz", None) is None:
        c.index = idx.tz_localize("UTC").tz_convert(NY)
    else:
        c.index = idx.tz_convert(NY)
    return c


def fetch_intraday(tickers: list[str], prepost: bool = False, field: str = "Close") -> pd.DataFrame:
    import yfinance as yf

    def load():
        return yf.download(tickers, period="5d", interval="5m", prepost=prepost,
                           auto_adjust=False, progress=False, threads=True)
    return _close_frame(CACHE.get(("intra", tuple(tickers), prepost), 60, load), tickers, field)


def day_volume(vol: pd.DataFrame) -> dict[str, float]:
    """A legutolsó kereskedési nap eddigi forgalma (darab) tickerenként, 5 perces bárokból."""
    reg = _regular(vol.sort_index())
    if reg.empty:
        return {}
    v = reg[reg.index.date == reg.index[-1].date()].sum()
    return {t: float(x) for t, x in v.items() if x > 0}


SECTORS = {"Technology": "Technológia", "Semiconductors": "Félvezetők", "Media": "Média",
           "Retail": "Kiskereskedelem", "Banking": "Bank", "Financial Services": "Pénzügy",
           "Insurance": "Biztosítás", "Pharmaceuticals": "Gyógyszer", "Biotechnology": "Biotechnológia",
           "Health Care": "Egészségügy", "Life Sciences Tools & Services": "Egészségügy",
           "Automobiles": "Autóipar", "Energy": "Energia", "Utilities": "Közmű", "Real Estate": "Ingatlan",
           "Aerospace & Defense": "Repülés, védelem", "Machinery": "Gépipar", "Telecommunication": "Távközlés",
           "Communications": "Kommunikáció", "Beverages": "Ital", "Food Products": "Élelmiszer",
           "Hotels, Restaurants & Leisure": "Vendéglátás, szabadidő", "Chemicals": "Vegyipar",
           "Airlines": "Légi közlekedés", "Logistics & Transportation": "Logisztika", "Road & Rail": "Szállítás",
           "Consumer products": "Fogyasztási cikk", "Electrical Equipment": "Elektromos berendezés",
           "Industrial Conglomerates": "Ipari konglomerátum", "Commercial Services & Supplies": "Üzleti szolgáltatás",
           "Professional Services": "Üzleti szolgáltatás", "Building": "Építőipar", "Construction": "Építőipar",
           "Metals & Mining": "Bányászat", "Textiles, Apparel & Luxury Goods": "Ruházat, luxus",
           "Tobacco": "Dohány", "Diversified Consumer Services": "Fogyasztói szolgáltatás",
           "Trading Companies & Distributors": "Kereskedelem", "Distributors": "Kereskedelem",
           "Packaging": "Csomagolás", "Leisure Products": "Szabadidő"}


def fetch_info(tickers: list[str], path) -> dict[str, dict[str, Any]]:
    """Név, ágazat, piaci érték a Finnhub cégprofiljából (a Yahoo ezt 401-gyel tiltja).
    Fájlba mentve; csak a hiányzókat kéri le, hetente frissít. 60 lekérés/perc."""
    import json
    import requests
    from ..config import get_secret
    from ..data.finnhub import finnhub_symbol
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if old and time.time() - path.stat().st_mtime > 7 * 86400:
        old = {}
    key = get_secret("FINNHUB_API_KEY")
    if not key:
        return old
    for t in [t for t in tickers if t not in old]:
        try:
            p = requests.get("https://finnhub.io/api/v1/stock/profile2",
                             params={"symbol": finnhub_symbol(t), "token": key}, timeout=20).json()
        except Exception:  # noqa: BLE001 - hiányzó adat: üres mezők
            continue
        cap = p.get("marketCapitalization")   # millió dollár
        old[t] = {"name": p.get("name"), "sector": SECTORS.get(p.get("finnhubIndustry"), p.get("finnhubIndustry")),
                  "cap": cap * 1e6 if cap else None}
        time.sleep(1.1)
    path.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
    return old


def fetch_daily(tickers: list[str], period: str = "3mo") -> pd.DataFrame:
    import yfinance as yf

    def load():
        raw = yf.download(tickers, period=period, interval="1d", auto_adjust=False,
                          progress=False, threads=True)
        c = _close_frame(raw, tickers)
        c.index = pd.DatetimeIndex(c.index.date)
        return c
    return CACHE.get(("daily", tuple(tickers), period), 3600, load)


def fetch_chart(ticker: str, tf: str) -> dict[str, Any]:
    import yfinance as yf
    period, interval = TIMEFRAMES[tf]
    sym = INDEX_SYMBOL.get(ticker, ticker)

    def load():  # napi gyertyáknál 1 év, hogy az alakzatokhoz legyen előzmény
        h = yf.Ticker(sym).history(period="1y" if interval == "1d" else period, interval=interval,
                                   auto_adjust=False)
        return chart_payload(ticker, tf, h)
    return CACHE.get(("chart", ticker, tf), 60 if tf in ("1m", "1D", "1W") else 900, load)


def chart_payload(ticker: str, tf: str, h: pd.DataFrame) -> dict[str, Any]:
    if h is None or h.empty:
        return {"ticker": ticker, "tf": tf, "points": []}
    from ..report.indicators import CANDLES, candle_patterns
    h = h.dropna(subset=["Close"])
    marks = pd.DataFrame()
    if {"Open", "High", "Low"} <= set(h.columns) and TIMEFRAMES[tf][1] == "1d":
        marks = candle_patterns(h.rename(columns=str.lower))
        months = {"1M": 1, "6M": 6}.get(tf)
        if months:
            h = h[h.index > h.index[-1] - pd.DateOffset(months=months)]
    s = h["Close"]
    base = None
    if tf in ("1m", "1D"):   # csak a legutolsó kereskedési nap, az előző zárásához mérve
        last_day = s.index[-1].date()
        before = s[s.index.date < last_day]
        base = float(before.iloc[-1]) if len(before) else None
        s = s[s.index.date == last_day]
    h = h.reindex(s.index)
    col = lambda c: h[c].fillna(h["Close"]) if c in h else h["Close"]  # noqa: E731
    vol = h["Volume"].fillna(0) if "Volume" in h else pd.Series(0, index=s.index)
    pts = [[int(ts.timestamp() * 1000), round(float(v), 4), float(vol[ts]), round(float(col("Open")[ts]), 4),
            round(float(col("High")[ts]), 4), round(float(col("Low")[ts]), 4)] for ts, v in s.items()]
    # felismert gyertyaalakzatok: [pont sorszáma, név, irány]
    mk = [[i, name, CANDLES[name]] for i, ts in enumerate(s.index) if ts in marks.index
          for name in marks.columns[marks.loc[ts].to_numpy()]]
    return {"ticker": ticker, "tf": tf, "points": pts, "marks": mk,
            "last": float(s.iloc[-1]), "first": base if base is not None else float(s.iloc[0]),
            "intraday": TIMEFRAMES[tf][1] != "1d"}
