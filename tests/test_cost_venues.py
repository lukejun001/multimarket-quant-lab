"""Costs follow the venue and the account size named in lab.toml (`[costs]`). No network: fee schedules are constants
read from each venue's own page, and the order book here is a made-up one."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mqlab.adapters import binance_spot
from mqlab.adapters._us_equity import us_stock_cost_model
from mqlab.api import BacktestInputs


def test_the_broker_in_settings_decides_what_a_share_costs(monkeypatch):
    monkeypatch.setenv("MQLAB_COSTS_US_EQUITIES", "alpaca")
    model = us_stock_cost_model(etf=True)
    # $10,000 of a $100 share bought, then sold: only the sale pays the SEC fee ($20.60 per million), both pay the audit-trail fee.
    assert 2 * model.fee(100.0, 100) == pytest.approx(10_000 * 0.0000206 + 2 * 100 * 0.000003)
    assert model.min_fee == 0 and model.fee(100.0, 1) < 0.01                    # no commission and no minimum: one share costs a fraction of a cent
    assert model.financing_bps_annual == 650.0 and model.borrow_bps_annual == 0.0 and us_stock_cost_model(etf=False).borrow_bps_annual == 30.0
    assert "Alpaca" in model.notes and model.sources
    monkeypatch.setenv("MQLAB_COSTS_US_EQUITIES", "ibkr_fixed")
    assert us_stock_cost_model(etf=True).fee(100.0, 100) == pytest.approx(1.0)  # $0.005 a share with a $1 minimum
    assert us_stock_cost_model(etf=True, broker="alpaca").min_fee == 0          # an explicit broker overrides the setting
    monkeypatch.setenv("MQLAB_COSTS_US_EQUITIES", "nowhere")
    with pytest.raises(ValueError, match="alpaca"):
        us_stock_cost_model(etf=True)


def test_a_backtest_is_run_at_the_size_of_the_account(monkeypatch):
    """A $1 minimum fee is nothing to a large account and several basis points to a small one, so the size is part of the result."""
    index = pd.date_range("2026-01-01", periods=30, freq="D", tz="UTC")
    prices = pd.DataFrame({"x:A": 100.0 * (1 + 0.001 * np.arange(30))}, index=index)
    weights = pd.DataFrame({"x:A": [1.0, 0.0] * 15}, index=index)
    data = BacktestInputs(prices, None, None, {"x:A": us_stock_cost_model(True, "ibkr_fixed")}, {"x:A": 1.0}, 252.0, "1d")
    monkeypatch.setenv("MQLAB_COSTS_ACCOUNT_SIZE", "2000")
    small = data.run(weights, "in_and_out", {})
    monkeypatch.setenv("MQLAB_COSTS_ACCOUNT_SIZE", "1000000")
    large = data.run(weights, "in_and_out", {})
    assert small.meta["capital"] == 2000 and large.meta["capital"] == 1_000_000
    assert small.metrics["total_cost_frac_of_capital"] > 2 * large.metrics["total_cost_frac_of_capital"]
    assert data.run(weights, "in_and_out", {}, capital=5_000).meta["capital"] == 5_000        # an explicit size still wins
    monkeypatch.setenv("MQLAB_COSTS_ACCOUNT_SIZE", "0")
    with pytest.raises(ValueError, match="account_size"):
        data.run(weights, "in_and_out", {})


def test_crypto_spot_is_charged_as_the_venue_in_settings_and_binance_us_by_order_size(monkeypatch):
    adapter, btc = binance_spot.BinanceSpot(), SimpleNamespace(symbol="BTCUSDT")
    assert adapter.cost_model(btc).fee_bps == 10.0                                             # the pinned default: Binance's own schedule
    monkeypatch.setenv("MQLAB_COSTS_CRYPTO_SPOT", "binance_us")
    table = binance_spot.BINANCE_US_BOOK_COST_BPS["BTCUSDT"]
    assert list(table) == sorted(table) and list(table.values()) == sorted(table.values())     # a bigger order never costs less
    monkeypatch.setenv("MQLAB_COSTS_ACCOUNT_SIZE", "10000")
    model = adapter.cost_model(btc)
    assert model.fee_bps == 1.9 and model.half_spread_bps == table[10_000] and model.impact_coeff == 0.0 and "MEASURED" in model.notes
    monkeypatch.setenv("MQLAB_COSTS_ACCOUNT_SIZE", "1001")
    assert adapter.cost_model(btc).half_spread_bps == table[2_500]                            # the next measured size up, never the one below
    unknown = adapter.cost_model(SimpleNamespace(symbol="NEWCOINUSDT")).half_spread_bps
    assert unknown >= max(row[2_500] for row in binance_spot.BINANCE_US_BOOK_COST_BPS.values() if 2_500 in row)
    monkeypatch.setenv("MQLAB_COSTS_ACCOUNT_SIZE", "5000000")
    with pytest.raises(ValueError, match="only deep enough"):
        adapter.cost_model(btc)
    monkeypatch.setenv("MQLAB_COSTS_CRYPTO_SPOT", "somewhere")
    with pytest.raises(ValueError, match="binance_us"):
        adapter.cost_model(btc)


def test_a_paper_fill_on_binance_us_walks_its_book_for_the_order_size(monkeypatch):
    adapter = binance_spot.BinanceSpot()
    monkeypatch.setattr(adapter, "live_quote", lambda symbol: {"bid": 49_999.0, "ask": 50_001.0, "ts": "now", "source": "book"})
    assert adapter.fill_quote("BTCUSDT", 0.1)["ask"] == 50_001.0                              # the pinned default venue: its own top of book
    monkeypatch.setenv("MQLAB_COSTS_CRYPTO_SPOT", "binance_us")
    # Binance.US: mid 100 (a different price level on purpose), $1,000 at the touch, then $1,000 a level 10 bp further out each side.
    book = {"bids": [["99.9", "10.01001001"], ["99.8", "20.0"]], "asks": [["100.1", "9.99000999"], ["100.2", "20.0"]]}
    monkeypatch.setattr(adapter.http, "get_json", lambda url, params=None: book)
    small = adapter.fill_quote("BTCUSDT", 0.01)                                                # $500: inside the first level, 10 bp from the mid
    assert small["source"] == "book" and small["venue"] == "binance_us" and small["order_usd"] == pytest.approx(500.0)
    assert small["ask"] == pytest.approx(50_000 * 1.001, rel=1e-6) and small["bid"] == pytest.approx(50_000 * 0.999, rel=1e-6)
    large = adapter.fill_quote("BTCUSDT", -0.04)                                               # $2,000: both levels, about 15 bp on average
    assert large["ask"] - 50_000 == pytest.approx(50_000 * 0.0015, rel=0.01) and large["ask"] > small["ask"] and large["bid"] < small["bid"]
    with pytest.raises(ValueError, match="cannot fill"):
        adapter.fill_quote("BTCUSDT", 1.0)                                                     # $50,000 is more than this book shows

    def down(url, params=None):
        raise OSError("no answer")
    monkeypatch.setattr(adapter.http, "get_json", down)
    fallback = adapter.fill_quote("BTCUSDT", 0.1)                                              # $5,000 with Binance.US unreachable: the measured table
    assert fallback["source"] == "measured_table"
    assert fallback["ask"] == pytest.approx(50_000 * (1 + binance_spot.BINANCE_US_BOOK_COST_BPS["BTCUSDT"][5_000] / 1e4))
