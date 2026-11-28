"""Egyszerű, fájl alapú gyorsítótár a letöltött adatokhoz (data_cache/).

Miért kell: az ingyenes Alpha Vantage csomag kb. napi 25 lekérést enged, és a
yfinance-t sem illik feleslegesen terhelni. A gyorsítótár kulcsa a lekérés
összes paraméteréből képzett hash, így más időszak / intervallum külön fájl.

Formátum: pickle (megőrzi a tz-aware indexet és a dtype-okat, nincs extra
függőség). Csak saját, helyben letöltött adatot tárolunk benne; idegen
forrásból származó .pkl fájlt ne tegyél a mappába.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd


class DataCache:
    """DataFrame-ek mentése/betöltése paraméterkulcs alapján, opcionális lejárattal."""

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)

    @staticmethod
    def make_key(namespace: str, **params: Any) -> str:
        payload = json.dumps(params, sort_keys=True, default=str)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        safe_ns = "".join(c if c.isalnum() or c in "-_" else "_" for c in namespace)
        return f"{safe_ns}_{digest}"

    def path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.pkl"

    def load(self, key: str, max_age: pd.Timedelta | None = None) -> pd.DataFrame | None:
        """Betölti a gyorsítótárazott adatot, vagy None-t ad, ha nincs / lejárt."""
        p = self.path(key)
        if not p.exists():
            return None
        if max_age is not None:
            age_s = time.time() - p.stat().st_mtime
            if age_s > max_age.total_seconds():
                return None
        return pd.read_pickle(p)

    def save(self, key: str, df: pd.DataFrame) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        p = self.path(key)
        tmp = p.with_suffix(".tmp")
        df.to_pickle(tmp)
        tmp.replace(p)  # atomikus csere: félbeszakadt írás nem hagy sérült cache-t
        return p


def is_closed_period(end: str | None, tz: str) -> bool:
    """True, ha az időszak vége a múltban van (az adat már nem változhat).

    Lezárt időszakot nem kell újra letölteni; nyitott (end=None vagy mai/jövőbeli
    vég) időszaknál a gyorsítótár lejárati idővel működik.
    """
    if end is None:
        return False
    end_ts = pd.Timestamp(end)
    if end_ts.tzinfo is None:
        end_ts = end_ts.tz_localize(tz)
    return end_ts < pd.Timestamp.now(tz=tz).normalize()
