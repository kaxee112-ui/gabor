"""Adatgyűjtő modul tesztjei. Hálózat nélkül futnak: a yfinance-t
lecseréljük mintaadatra."""
import os

import pandas as pd
import pytest

from tozsde.config import get_secret
from tozsde.data import PRICE_COLUMNS, DataCache, YFinancePriceProvider
from tozsde.data.cache import is_closed_period

NY = "America/New_York"


# ---------------------------------------------------------------- yfinance --
def _raw_daily(days=("2024-01-12", "2024-01-16", "2024-01-17")):
    idx = pd.DatetimeIndex(pd.to_datetime(list(days))).tz_localize(NY)
    n = len(idx)
    return pd.DataFrame({
        "Open": [100.0 + i for i in range(n)], "High": [102.0 + i for i in range(n)],
        "Low": [99.0 + i for i in range(n)], "Close": [101.0 + i for i in range(n)],
        "Adj Close": [100.5 + i for i in range(n)], "Volume": [1e6] * n,
    }, index=idx)


class FakeHistory:
    def __init__(self, df):
        self.df, self.calls = df, []

    def __call__(self, ticker, start, end, interval):
        self.calls.append((ticker, start, end, interval))
        return self.df


def test_daily_bar_stamped_at_market_close():
    p = YFinancePriceProvider(history_fn=FakeHistory(_raw_daily()))
    df = p.get_prices("AAPL", "2024-01-12", "2024-01-17")
    assert list(df.columns) == PRICE_COLUMNS
    assert str(df.index.tz) == NY
    assert df.index[0] == pd.Timestamp("2024-01-12 16:00", tz=NY)
    assert df.index.is_monotonic_increasing and df.index.is_unique


def test_yf_end_is_inclusive():
    fake = FakeHistory(_raw_daily())
    YFinancePriceProvider(history_fn=fake).get_prices("AAPL", "2024-01-12", "2024-01-17")
    assert fake.calls[0][2] == "2024-01-18"  # yfinance end kizáró


def test_unfinished_bar_is_dropped():
    p = YFinancePriceProvider()
    now = pd.Timestamp("2024-01-17 11:00", tz=NY)  # nap közben, zárás előtt
    df = p.normalize(_raw_daily(), "1d", now=now)
    assert df.index[-1] == pd.Timestamp("2024-01-16 16:00", tz=NY)


def test_output_timezone_conversion():
    p = YFinancePriceProvider(timezone="UTC")
    df = p.normalize(_raw_daily(), "1d")
    assert df.index[0] == pd.Timestamp("2024-01-12 21:00", tz="UTC")


def test_intraday_bar_stamped_at_end():
    idx = pd.DatetimeIndex(["2024-01-12 09:30", "2024-01-12 09:35"]).tz_localize(NY)
    raw = _raw_daily(("2024-01-12", "2024-01-13")).set_axis(idx)
    df = YFinancePriceProvider().normalize(raw, "5m")
    assert df.index[0] == pd.Timestamp("2024-01-12 09:35", tz=NY)


def test_price_cache_avoids_second_download(tmp_path):
    fake = FakeHistory(_raw_daily())
    p = YFinancePriceProvider(cache=DataCache(tmp_path), history_fn=fake)
    a = p.get_prices("AAPL", "2024-01-12", "2024-01-17")
    b = p.get_prices("AAPL", "2024-01-12", "2024-01-17")
    assert len(fake.calls) == 1
    pd.testing.assert_frame_equal(a, b)
    assert str(b.index.tz) == NY


def test_empty_price_raises():
    p = YFinancePriceProvider(history_fn=FakeHistory(pd.DataFrame()))
    with pytest.raises(ValueError):
        p.get_prices("XXXX", "2024-01-01", "2024-01-31")


# -------------------------------------------------------------- config/env --
def test_get_secret_reads_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("TOZSDE_TEST_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("TOZSDE_TEST_KEY=abc123\n", encoding="utf-8")
    try:
        assert get_secret("TOZSDE_TEST_KEY", env_file=env) == "abc123"
    finally:
        os.environ.pop("TOZSDE_TEST_KEY", None)


def test_env_var_wins_over_env_file(tmp_path, monkeypatch):
    monkeypatch.setenv("TOZSDE_TEST_KEY", "from_shell")
    env = tmp_path / ".env"
    env.write_text("TOZSDE_TEST_KEY=from_file\n", encoding="utf-8")
    assert get_secret("TOZSDE_TEST_KEY", env_file=env) == "from_shell"


def test_is_closed_period():
    assert is_closed_period("2020-01-01", NY)
    assert not is_closed_period(None, NY)


def test_env_file_with_bom_is_read(tmp_path, monkeypatch):
    monkeypatch.delenv("TOZSDE_BOM_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_bytes("TOZSDE_BOM_KEY=xyz\n".encode("utf-8-sig"))
    try:
        assert get_secret("TOZSDE_BOM_KEY", env_file=env) == "xyz"
    finally:
        os.environ.pop("TOZSDE_BOM_KEY", None)
