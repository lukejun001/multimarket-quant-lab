"""Coinbase US perpetual-style futures against the live public API: bars from the venue's first day, agreement with
spot Bitcoin on another exchange, the contract's real terms, and the funding recorder (the venue keeps no history)."""
import pandas as pd
import pytest

from mqlab import Lab, adapters
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("coinbase_perp")


def test_verify_fetches_real_bars(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    daily, hourly = result.checks
    assert daily["rows"] == 92 and daily["first_ts"].startswith("2025-08-01") and daily["last_ts"].startswith("2025-10-31")
    assert 150 <= hourly["rows"] <= 168                                    # a week of hours, less any the venue was shut for


def test_daily_bars_are_canonical_and_start_when_the_contract_did(adapter):
    df = adapter.history("BIP", "bars", "2025-08-01", "2025-11-01", "1d")
    assert_canonical_bars(df, min_rows=92)
    assert (df.index.to_series().diff().dropna() == pd.Timedelta("1D")).all() and (df["volume"] > 0).all()
    assert len(adapter.history("BIP", "bars", "2025-01-01", "2025-07-01", "1d")) == 0      # before the first trade: nothing, not index prints


def test_the_perpetual_tracks_bitcoin_on_an_independent_exchange(adapter):
    perp = adapter.history("BIP", "bars", "2025-08-01", "2025-11-01", "1d")["close"]
    spot = adapters.get("binance_spot").history("BTCUSDT", "bars", "2025-08-01", "2025-11-01", "1d")["close"]
    joined = pd.concat([perp, spot], axis=1, keys=["perp", "spot"]).dropna()
    assert len(joined) == 92 and ((joined["perp"] / joined["spot"] - 1).abs() < 0.01).all(), joined


def test_contract_terms_and_costs_are_real_values(adapter):
    btc, eth = adapter.instrument("BIP"), adapter.instrument("ETP")
    assert (btc.multiplier, eth.multiplier, btc.lot_size, btc.quote) == (0.01, 0.1, 1.0, "USD") and btc.meta["product_id"].startswith("BIP-")
    model = adapter.cost_model(btc)
    assert model.has_funding and model.fee_bps > 0 and "ASSUMPTION" not in model.notes and "assumptions" in model.notes and model.sources
    quote = adapter.live_quote("BIP")
    assert quote["source"] == "book" and 0 < quote["bid"] < quote["ask"] and (quote["ask"] - quote["bid"]) / quote["ask"] < 0.01
    with pytest.raises(KeyError):
        adapter.instrument("DOGE")


def test_funding_is_recorded_once_per_hour_and_served_back(adapter, tmp_path, monkeypatch):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path))
    assert adapter.recorded("BIP") == {"hours": 0, "days": 0.0, "coverage": 0.0}
    first = adapter.record_funding()
    assert first["BIP"]["recorded"] and first["ETP"]["recorded"] and abs(first["BIP"]["rate"]) < 0.01      # an hourly rate, a fraction of notional
    again = adapter.record_funding()
    assert again["BIP"]["hours"] == 1 or again["BIP"]["recorded"]          # the same hour is not written twice (a new hour may have begun)
    from mqlab.types import DataKind
    served = adapter.fetch("BIP", DataKind.FUNDING, None, pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=2), "native")
    assert len(served) == again["BIP"]["hours"] and list(served.columns) == ["rate"] and served["rate"].iloc[0] == first["BIP"]["rate"]


def test_a_backtest_through_the_lab_charges_costs(adapter):
    res = Lab().backtest("buy_and_hold", ["coinbase_perp:BIP"], "2025-08-01", "2025-11-01", "1d")
    assert res.n_trades == 1 and res.costs["fees"] > 0 and res.costs["spread_slippage_impact"] > 0 and res.metrics["n_periods"] == 91
