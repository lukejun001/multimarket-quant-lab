"""Shared test setup.

Tests marked `live` fetch REAL historical data over the network — that is the point of them; they are what
backs a registry status. Set MQLAB_OFFLINE=1 to skip them (the skip is reported, never counted as a pass).
"""
import os

import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("MQLAB_OFFLINE") == "1":
        skip = pytest.mark.skip(reason="MQLAB_OFFLINE=1: real-data test not run")
        for item in items:
            if "live" in item.keywords:
                item.add_marker(skip)


@pytest.fixture(autouse=True)
def _costs_do_not_follow_the_working_settings(monkeypatch):
    """lab.toml says where the lab's owner trades and how big the account is. Expected numbers in tests are written
    for the generic model, so pin it; a test about another venue sets these itself."""
    for key, value in {"MQLAB_COSTS_US_EQUITIES": "ibkr_fixed", "MQLAB_COSTS_CRYPTO_SPOT": "binance", "MQLAB_COSTS_ACCOUNT_SIZE": "1000000",
                       "MQLAB_RESEARCH_MAX_COST_TO_MOVE": "0", "MQLAB_ACCESS_CLOSED_VENUES": ""}.items():
        monkeypatch.setenv(key, value)


@pytest.fixture(scope="session")
def lab():
    from mqlab import Lab
    return Lab()


def assert_canonical_bars(df, min_rows=1):
    """Shared checks every adapter's real bars must pass."""
    import pandas as pd
    assert len(df) >= min_rows, f"expected at least {min_rows} rows, got {len(df)}"
    assert isinstance(df.index, pd.DatetimeIndex) and str(df.index.tz) == "UTC" and df.index.is_monotonic_increasing and df.index.is_unique
    assert {"open", "high", "low", "close", "volume"} <= set(df.columns)
    if df.attrs.get("allow_nonpositive"):       # series that can settle at or below zero (a losing binary contract, a negative-priced future)
        assert df[["open", "high", "low", "close"]].notna().all().all()
    else:
        assert (df[["open", "high", "low", "close"]] > 0).all().all()
    assert (df["high"] >= df[["open", "close"]].max(axis=1) - 1e-9).all() and (df["low"] <= df[["open", "close"]].min(axis=1) + 1e-9).all()
    assert df.attrs["manifest"]["rows"] == len(df) and df.attrs["manifest"]["sha256"]
