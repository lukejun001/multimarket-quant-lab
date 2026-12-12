"""World Bank Pink Sheet monthly commodity prices against the real workbook. Nothing here is mocked.

A cold run downloads the Commodity Markets page and the 0.6 MB workbook once or twice, and two daily futures histories
from the `yahoo` adapter for the cross-check. (One test builds a tiny hostile zip in memory: that is a parser-safety
test, not market data.)
"""
import importlib.util
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.base import AdapterUnavailable
from mqlab.adapters.worldbank_commodities import FUTURES_PROXY, MAIN, read_xlsx_sheet, symbol_for
from mqlab.costs import ZERO
from mqlab.engines.vector import run_weights
from mqlab.types import DataKind, MarketType

pytestmark = pytest.mark.live

FULL = dict(start="1960-01-01", end="2026-01-01", interval="1M")


def utc(text):
    return pd.Timestamp(text, tz="UTC")


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("worldbank_commodities")


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("example_worldbank_commodities", Path(__file__).resolve().parents[1] / "examples" / "worldbank_commodities.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def panel(adapter, example):
    return pd.DataFrame({s: adapter.history(s, "curve", **example.WINDOW)["price"] for s in example.UNIVERSE})


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    brent, gold, urea = result.checks
    assert brent["rows"] == 288 and brent["first_ts"].startswith("2000-01-01") and brent["last_ts"].startswith("2023-12-01")
    assert gold["rows"] == 768 and gold["first_ts"].startswith("1960-01-01") and gold["last_ts"].startswith("2023-12-01")
    assert urea["rows"] == 168 and urea["first_ts"].startswith("2010-01-01")
    assert adapter.last_url.startswith("https://thedocs.worldbank.org/") and adapter.last_url.endswith("CMO-Historical-Data-Monthly.xlsx")


def test_monthly_curve_is_canonical_and_has_no_missing_month(adapter):
    for symbol, first, rows in (("CRUDE_OIL_BRENT", "1960-01-01", 792), ("GOLD", "1960-01-01", 792), ("CRUDE_OIL_WTI", "1982-01-01", 528)):
        frame = adapter.history(symbol, "curve", **FULL)
        assert isinstance(frame.index, pd.DatetimeIndex) and str(frame.index.tz) == "UTC" and frame.index.name == "ts"
        assert frame.index.is_monotonic_increasing and frame.index.is_unique and list(frame.columns) == ["price"]
        assert len(frame) == rows == frame.attrs["manifest"]["rows"] and frame.attrs["manifest"]["sha256"]
        assert frame.index[0] == utc(first) and frame.index[-1] == utc("2025-12-01")                      # end is exclusive; WTI simply starts in 1982
        assert (frame.index.day == 1).all() and (frame.index == frame.index.normalize()).all()           # stamped at the first day of the month
        months = frame.index.year * 12 + frame.index.month
        assert (np.diff(months) == 1).all()                                                              # every month present, none repeated
        assert frame["price"].notna().all() and (frame["price"] > 0).all()
    quarter = adapter.history("GOLD", "curve", "2020-06-01", "2020-09-01", "1M")
    assert list(quarter.index) == [utc("2020-06-01"), utc("2020-07-01"), utc("2020-08-01")]              # start inclusive, end exclusive
    with pytest.raises(ValueError):
        adapter.history("GOLD", "bars", "2020-01-01", "2021-01-01", "1M")                                # monthly averages have no OHLC: no bars
    with pytest.raises(ValueError, match="1M"):
        adapter.fetch("GOLD", DataKind.CURVE, utc("2020-01-01"), utc("2021-01-01"), "1d")


def test_well_known_levels_match_public_record(adapter):
    brent = adapter.history("CRUDE_OIL_BRENT", "curve", **FULL)["price"]
    assert brent.loc[:"2021"].idxmax() == utc("2008-07-01") and 132.0 <= brent[utc("2008-07-01")] <= 135.0   # July 2008 peak: about USD 133/bbl monthly average
    assert brent.loc["2005":"2025"].idxmin() == utc("2020-04-01") and 18.0 <= brent[utc("2020-04-01")] <= 27.0  # April 2020 trough (spot 18, front future 27)
    assert brent[utc("2008-12-01")] < 45 and brent[utc("2014-06-01")] > 105 and brent[utc("2016-01-01")] < 32   # the 2008 and 2014-16 collapses
    gold = adapter.history("GOLD", "curve", **FULL)["price"]
    assert (gold.loc["1960":"1967"] == 35.0).all()                                                       # the Bretton Woods official price
    assert gold[utc("2020-08-01")] == pytest.approx(1968.6, abs=2.0)                                     # LBMA average for August 2020
    assert gold[gold > 2000].index[0] == utc("2023-12-01") and gold[utc("2023-12-01")] == pytest.approx(2026.0, abs=3.0)   # first month above USD 2,000
    wti = adapter.history("CRUDE_OIL_WTI", "curve", **FULL)["price"]
    assert wti.loc["2005":"2025"].idxmin() == utc("2020-04-01") and wti[utc("2020-04-01")] < 20          # the month the front future settled below zero
    average = adapter.history("CRUDE_OIL_AVERAGE", "curve", "2000-01-01", "2026-01-01", "1M")["price"]
    dubai = adapter.history("CRUDE_OIL_DUBAI", "curve", "2000-01-01", "2026-01-01", "1M")["price"]
    mean3 = (brent.loc["2000":] + wti.loc["2000":] + dubai) / 3.0
    assert (average - mean3).abs().max() < 0.11                                                          # "average" is the mean of the three, to rounding


def test_monthly_averages_agree_with_front_month_futures_from_yahoo(adapter):
    yahoo = adapters.get("yahoo")
    for symbol, tolerance_p95, tolerance_max in (("CRUDE_OIL_WTI", 0.015, 0.03), ("GOLD", 0.015, 0.03)):
        future = FUTURES_PROXY[symbol]
        bars = yahoo.history(future, "bars", "2010-01-01", "2024-01-01")
        closes = bars["close_raw"] if "close_raw" in bars else bars["close"]
        monthly = closes.groupby(closes.index.tz_localize(None).to_period("M")).mean()
        monthly.index = monthly.index.to_timestamp().tz_localize("UTC")
        pink = adapter.history(symbol, "curve", "2010-01-01", "2024-01-01", "1M")["price"]
        both = pd.DataFrame({"pink": pink, "future": monthly}).dropna()
        assert len(both) == 168
        gap = (both["pink"] / both["future"] - 1.0).abs()
        assert gap.median() < 0.005 and gap.quantile(0.95) < tolerance_p95 and gap.max() < tolerance_max, (symbol, gap.describe())
        assert np.corrcoef(both["pink"].pct_change().dropna(), both["future"].pct_change().dropna())[0, 1] > 0.99


def test_instruments_carry_units_and_the_cost_model_is_a_declared_proxy(adapter):
    main = {i.symbol: i for i in adapter.list_instruments()}
    assert set(main) == set(MAIN) and len(main) == 39
    everything = adapter.list_instruments(all=True)
    assert len(everything) >= 70 and {"TEA_COLOMBO", "RICE_VIET_NAMESE_5", "SUNFLOWER_OIL"} <= {i.symbol for i in everything}
    assert [i.symbol for i in adapter.list_instruments(sector="precious_metals")] == ["GOLD", "SILVER", "PLATINUM"]
    for inst in main.values():
        assert inst.market_type is MarketType.COMMODITY and inst.tradable is False and inst.settlement == "none" and inst.quote == "USD"
        assert inst.meta["unit"] and inst.meta["sector"] == MAIN[inst.symbol] and "second business day" in inst.meta["publication_lag"]
    assert main["CRUDE_OIL_BRENT"].meta["unit"] == "$/bbl" and main["GOLD"].meta["unit"] == "$/troy oz" and main["UREA"].meta["unit"] == "$/mt"
    assert main["NATURAL_GAS_US"].meta["unit"] == "$/mmbtu" and main["COCOA"].meta["unit"] == "$/kg" and main["IRON_ORE_CFR_SPOT"].meta["unit"] == "$/dmtu"
    assert main["CRUDE_OIL_BRENT"].name == "Crude oil, Brent" and main["POTASSIUM_CHLORIDE"].name == "Potassium chloride"
    assert main["CRUDE_OIL_WTI"].meta["first_month"] == "1982-01" and main["CRUDE_OIL_WTI"].meta["futures_proxy_on_yahoo"] == "CL=F"
    assert main["GOLD"].meta["workbook_updated"].startswith("Updated on")
    liquid, illiquid = adapter.cost_model(main["GOLD"]), adapter.cost_model(main["UREA"])
    assert liquid.trade_cost_frac(100.0, 1e6) == pytest.approx(10.0e-4) and illiquid.trade_cost_frac(100.0, 1e6) == pytest.approx(50.5e-4)
    for model in (liquid, illiquid):
        assert "PROXY COST, ALL ASSUMPTIONS" in model.notes and "cannot be bought or sold" in model.notes and model.sources
    assert adapter.limitations[MarketType.COMMODITY].startswith("Monthly AVERAGES")
    with pytest.raises(AdapterUnavailable, match="monthly average"):
        adapter.live_quote("GOLD")
    with pytest.raises(KeyError):
        adapter.instrument("UNOBTAINIUM")


def test_symbols_and_the_xlsx_reader(adapter):
    assert symbol_for("Crude oil, Brent") == "CRUDE_OIL_BRENT" and symbol_for("Rice, Thai 5% ") == "RICE_THAI_5"
    assert symbol_for("Potassium chloride **") == "POTASSIUM_CHLORIDE" and symbol_for("Tobacco, US import u.v.") == "TOBACCO_US_IMPORT_U_V"
    blob = adapter.http.get_bytes(adapter.last_url or adapter.workbook_url())                   # the real workbook
    rows = read_xlsx_sheet(blob, "Monthly Prices")
    assert rows[0]["A"].startswith("World Bank Commodity Price Data") and any(r.get("A") == "1960M01" for r in rows)
    assert any(r.get("A") == "2008M07" and float(r["C"]) == pytest.approx(133.9, abs=0.5) for r in rows)   # Brent is the third column
    with pytest.raises(ValueError, match="no sheet"):
        read_xlsx_sheet(blob, "No Such Sheet")
    hostile = io.BytesIO()                                                                      # parser safety: entity declarations are refused
    with zipfile.ZipFile(hostile, "w") as z:
        z.writestr("xl/_rels/workbook.xml.rels", '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><Relationships/>')
        z.writestr("xl/workbook.xml", "<workbook/>")
    with pytest.raises(ValueError, match="DOCTYPE"):
        read_xlsx_sheet(hostile.getvalue(), "Monthly Prices")


def test_momentum_signal_never_uses_unpublished_months(example, panel):
    assert panel.shape == (504, 38) and panel.notna().all().all() and "CRUDE_OIL_AVERAGE" not in panel
    weights = example.momentum_weights(panel)
    assert (weights.iloc[:12] == 0).all().all() and (weights.iloc[12:].abs().sum(axis=1).round(9) == 1.0).all()    # gross 1 once 12 months exist
    assert (weights.iloc[12:].sum(axis=1).abs() < 1e-9).all() and ((weights.iloc[12:] > 0).sum(axis=1) == 12).all()  # 12 long, 12 short, dollar neutral
    # Row M depends only on months <= M: recomputing on a truncated panel gives the same rows...
    cut = utc("2010-06-01")
    pd.testing.assert_frame_equal(example.momentum_weights(panel.loc[:cut]), weights.loc[:cut])
    # ...and corrupting every later month does not change them.
    corrupted = panel.copy()
    corrupted.loc[corrupted.index > cut] *= 3.0
    pd.testing.assert_frame_equal(example.momentum_weights(corrupted).loc[:cut], weights.loc[:cut])
    # The hand-ranked month agrees: the 12 strongest 12-month changes are the longs.
    signal = (panel.loc[cut] / panel.loc[utc("2009-06-01")] - 1.0).sort_values()
    assert set(signal.index[-12:]) == set(weights.loc[cut][weights.loc[cut] > 0].index) and set(signal.index[:12]) == set(weights.loc[cut][weights.loc[cut] < 0].index)
    # With lag=2 the engine first holds a position two rows after the first signal row: month M's signal is acted on in M+2.
    assert example.LAG == 2
    result = run_weights(panel, weights, ZERO, periods_per_year=12.0, lag=example.LAG)
    held = result.weights.abs().sum(axis=1)
    assert (held.iloc[:14] == 0).all() and held.iloc[14] > 0.99
    # The position held during month M+2 is the one ranked on month M (not M+1): compare signs with the lagged weights.
    month = utc("2010-08-01")
    assert set(result.weights.loc[month][result.weights.loc[month] > 0].index) == set(weights.loc[cut][weights.loc[cut] > 0].index)


def test_example_runs_on_real_data_and_charges_the_proxy_cost(example):
    out = example.main()
    assert out["market"] == "commodity" and out["engines"] == ["vector"] and out["metrics"]["n_periods"] == 503 and out["n_trades"] > 5000
    assert "NOT a tradable backtest" in out["what_this_is"] and out["rules"]["lag_months"] == 2
    assert out["costs"]["fees"] > 0 and out["costs"]["spread_slippage_impact"] > 0
    comparison = out["comparison"]
    net, free = comparison["momentum_lag2_net_of_proxy_costs"], comparison["momentum_lag2_no_costs"]
    assert net["cost_frac_of_capital"] > 0.05 and free["cost_frac_of_capital"] == 0.0 and net["cagr"] < free["cagr"]
    assert out["proxy_cost_bp_per_side"] == {"liquid_future_exists": 10.0, "no_liquid_future": 50.5, "note": out["proxy_cost_bp_per_side"]["note"]}
    # Time-averaging makes adjacent monthly changes positively autocorrelated (about +0.25 for a random walk).
    assert 0.15 < out["averaging_artefact"]["mean_autocorrelation_of_adjacent_monthly_changes"] < 0.40
    # The finding, stated as it came out: the only profitable variant is the one that cannot be traded.
    peeking = comparison["momentum_lag0_no_costs_NOT_ACHIEVABLE_USES_MONTH_M_BEFORE_IT_IS_PUBLISHED"]
    assert peeking["cagr"] > free["cagr"]
