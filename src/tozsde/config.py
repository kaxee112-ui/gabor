"""Konfiguráció betöltése a config/settings.yaml-ból és a .env-ből."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "settings.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Beolvassa a YAML konfigurációt dict-ként."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_secret(name: str) -> str | None:
    """API kulcs környezeti változóból (pl. ALPHAVANTAGE_API_KEY). Sosem a kódban."""
    return os.environ.get(name)
