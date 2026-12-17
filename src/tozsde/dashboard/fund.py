"""Befektetési alap (pl. CIB-nél vett Eurizon indexkövető) napi árfolyama a BAMOSZ-ról.

A BAMOSZ letöltés (bamosz.hu alapoldal, „Letöltés” gomb) az alap teljes
árfolyam-történetét adja CSV-ben; naponta egyszer töltjük le, fájlba mentve.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

URL = "https://www.bamosz.hu/bamosz-public-alapoldal-portlet/kuka.download"


def parse(text: str) -> pd.Series:
    """BAMOSZ CSV -> árfolyam (index: dátum). Csak a dátummal kezdődő, árral bíró sorok."""
    rows = []
    for line in text.splitlines():
        f = [x.strip('"') for x in line.split('","')]
        if len(f) > 1 and len(f[0]) == 10 and f[0][4] == "/" and f[1]:
            rows.append((pd.Timestamp(f[0].replace("/", "-")), float(f[1].replace(",", "."))))
    return pd.Series(dict(rows)).sort_index()


def fetch(isin: str, path: Path) -> pd.Series:
    """Árfolyam a BAMOSZ-ról, a fájl legfeljebb 12 órás (különben újratölt; hiba esetén a régi marad)."""
    if not path.exists() or time.time() - path.stat().st_mtime > 12 * 3600:
        import requests
        try:
            r = requests.post(URL, data={"isin": isin, "separator": ","}, timeout=30)
            r.raise_for_status()
            path.write_text(r.content.decode("iso-8859-2"), encoding="utf-8")
        except Exception:  # noqa: BLE001 - a mentett fájlból megy tovább
            if not path.exists():
                raise
    return parse(path.read_text(encoding="utf-8"))


def summary(px: pd.Series, since: str, units: float | None = None, invested: float | None = None) -> dict[str, Any]:
    """Hozam a vétel óta (a vétel napi vagy utána első árfolyamtól), évenként, grafikonpontokkal.
    Ha a befizetett összeg ismert, a nyereség a mostani érték (units × árfolyam) mínusz befizetés."""
    px = px[px.index >= pd.Timestamp(since)]
    first, last = float(px.iloc[0]), float(px.iloc[-1])
    years, prev = [], first
    for y, s in px.groupby(px.index.year):
        end = float(s.iloc[-1])
        years.append({"year": int(y), "ret": end / prev - 1, "from": f"{s.index[0]:%Y-%m-%d}",
                      "to": f"{s.index[-1]:%Y-%m-%d}"})
        prev = end
    total = last / first - 1
    return {"start": f"{px.index[0]:%Y-%m-%d}", "date": f"{px.index[-1]:%Y-%m-%d}",
            "first": first, "last": last, "total": total, "years": years,
            "units": units, "value": None if units is None else units * last,
            "invested": invested, "paid_pct": None if not (units and invested) else units * last / invested - 1,
            "gain": None if units is None else units * last - invested if invested else units * (last - first),
            "points": [[f"{d:%Y-%m-%d}", float(v)] for d, v in px.items()]}
