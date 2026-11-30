"""Konfiguráció betöltése a config/settings.yaml-ból és a .env-ből."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

_env_loaded = False


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Beolvassa a YAML konfigurációt dict-ként."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_env(path: str | Path = DEFAULT_ENV_FILE) -> bool:
    """Betölti a .env fájlt a környezeti változók közé.

    A már beállított környezeti változót NEM írja felül (override=False),
    így CI-ben / shellben megadott érték elsőbbséget élvez.
    Visszaad: True, ha volt betölthető fájl.
    """
    from dotenv import load_dotenv

    # utf-8-sig: a Windows Jegyzettömb BOM-mal is menthet, ami elrontaná az első kulcs nevét
    return bool(load_dotenv(path, override=False, encoding="utf-8-sig"))


def get_secret(name: str, env_file: str | Path | None = None) -> str | None:
    """API kulcs környezeti változóból (pl. FINNHUB_API_KEY). Sosem a kódban.

    Első híváskor betölti a projekt gyökerében lévő .env fájlt (ha van).
    Üres string esetén None-t ad vissza, hogy a hívó egyértelműen jelezhesse a hiányt.
    """
    global _env_loaded
    if env_file is not None:
        load_env(env_file)
    elif not _env_loaded:
        load_env()
        _env_loaded = True
    value = os.environ.get(name)
    return value or None


def own_tickers(cfg: dict[str, Any]) -> list[str]:
    """Gábor saját részvényei (data.own_tickers, "saját" címke), a configbeli
    sorrendben. Üres lista, ha nincs megadva."""
    return [str(t).upper() for t in cfg.get("data", {}).get("own_tickers") or []]


def is_own(cfg: dict[str, Any], ticker: str) -> bool:
    """Igaz, ha a ticker Gábor saját részvénye."""
    return ticker.upper() in own_tickers(cfg)


def new_tickers(cfg: dict[str, Any]) -> list[str]:
    """Friss tőzsdei bevezetések (data.new_tickers, "friss" címke)."""
    return [str(t).upper() for t in cfg.get("data", {}).get("new_tickers") or []]
