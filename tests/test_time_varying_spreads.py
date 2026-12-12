"""Dated half-spreads: an adapter may publish the half-spread of every bar (`half_spreads(symbols, index)`), and the
bar engine then charges that bar's figure in place of the cost model's static one. Without it nothing changes. Offline."""
import numpy as np
import pandas as pd
import pytest

from mqlab.adapters import base as adapter_base
from mqlab.api import Lab
from mqlab.costs import CostModel
from mqlab.engines.vector import run_weights
from mqlab.types import Instrument, MarketType

DAYS = pd.date_range("2001-03-01", periods=4, freq="D", tz="UTC", name="ts")
STATIC = CostModel(half_spread_bps=5.0)


def one_trip(spreads=None, model=STATIC):
    """Buy the whole account at the close of bar 1 (price 100), sell it all at the close of bar 2 (price 110)."""
    prices = pd.DataFrame({"A": [100.0, 100.0, 110.0, 110.0]}, index=DAYS)
    weights = pd.DataFrame({"A": [0.0, 1.0, 0.0, 0.0]}, index=DAYS)
    return run_weights(prices, weights, model, capital=1000.0, lag=0, spreads=spreads)


def dated(values, columns=("A",)):
    return pd.DataFrame({c: values for c in columns}, index=DAYS, dtype=float)


def test_without_dated_spreads_a_trade_costs_what_it_always_did():
    res = one_trip()
    # Buy: the first plan costs 1000 x 5 bp, so the order is resized to 1000 x (1 - 5 bp) and pays 5 bp of that.
    buy = 1000.0 * (1 - 5e-4) * 5e-4                       # 0.49975
    sell = 9.995 * 110.0 * 5e-4                            # 9.995 shares worth 1099.45 at 110: 0.549725
    assert res.costs["spread_slippage_impact"] == pytest.approx(buy + sell, abs=1e-12)
    assert res.costs["fees"] == 0.0 and res.n_trades == 2 and "trades_at_dated_half_spread" not in res.meta
    assert res.equity.iloc[-1] == pytest.approx((1000.0 - 999.5 - buy) + 1099.45 - sell, abs=1e-9)   # cash left after the buy, plus the sale


def test_no_frame_and_an_empty_frame_are_bit_for_bit_the_old_engine_on_a_real_mix_of_frictions():
    rng = np.random.default_rng(7)
    idx = pd.date_range("2010-01-01", periods=250, freq="B", tz="UTC")
    cols = ["x:A", "x:B", "y:C"]
    prices = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, (250, 3)), axis=0)), index=idx, columns=cols)
    prices.iloc[200:, 2] = np.nan                                                       # C stops trading: settled at its last price
    volumes = pd.DataFrame(rng.uniform(5e3, 5e4, (250, 3)), index=idx, columns=cols)
    weights = pd.DataFrame(rng.uniform(-0.6, 0.6, (250, 3)), index=idx, columns=cols)
    weights[rng.uniform(size=(250, 3)) < 0.3] = np.nan                                  # hold and drift on some bars
    models = {"x:A": CostModel(fee_bps=1.0, half_spread_bps=3.0, slippage_bps=1.0, impact_coeff=0.02, max_participation=0.05),
              "x:B": CostModel(fee_per_unit=0.005, min_fee=1.0, half_spread_bps=8.0, borrow_bps_annual=50.0, max_participation=0.1),
              "y:C": CostModel(fee_bps=2.0, half_spread_abs=0.05, slippage_bps=2.0, impact_coeff=0.01)}
    kw = dict(volumes=volumes, capital=250_000.0, gross_target_limit=1.5)
    before = run_weights(prices, weights, models, **kw)
    for res in (run_weights(prices, weights, models, spreads=None, **kw),
                run_weights(prices, weights, models, spreads=pd.DataFrame(np.nan, index=idx, columns=cols), **kw)):
        pd.testing.assert_series_equal(res.equity, before.equity, check_exact=True)
        pd.testing.assert_frame_equal(res.weights, before.weights, check_exact=True)
        assert res.costs == before.costs and res.n_trades == before.n_trades
        assert res.metrics["unfilled_turnover"] == before.metrics["unfilled_turnover"]
    assert before.n_trades > 100 and before.costs["spread_slippage_impact"] > 0
    # A frame that repeats each model's own figure charges the same, up to rounding.
    same = pd.DataFrame({c: models[c].half_spread_bps for c in cols}, index=idx)
    again = run_weights(prices, weights, models, spreads=same, **kw)
    assert again.equity.iloc[-1] == pytest.approx(before.equity.iloc[-1], rel=1e-12)
    assert again.costs["spread_slippage_impact"] == pytest.approx(before.costs["spread_slippage_impact"], rel=1e-12)


def test_a_dated_figure_replaces_the_static_one_on_its_bar_and_the_breakdown_says_so():
    static = one_trip()
    wide = one_trip(dated([np.nan, np.nan, 50.0, np.nan]))         # 50 bp on the bar of the sale only
    notional = 9.995 * 110.0                                       # what was sold: the same in both runs (a sale to zero is not resized)
    extra = notional * 45e-4                                       # 50 bp charged instead of 5 bp
    assert wide.costs["spread_slippage_impact"] - static.costs["spread_slippage_impact"] == pytest.approx(extra, abs=1e-9)
    assert static.equity.iloc[-1] - wide.equity.iloc[-1] == pytest.approx(extra, abs=1e-9)
    assert (wide.metrics["total_cost_frac_of_capital"] - static.metrics["total_cost_frac_of_capital"]) * 1000.0 == pytest.approx(extra, abs=1e-9)
    assert wide.costs["fees"] == static.costs["fees"] == 0.0 and wide.meta["trades_at_dated_half_spread"] == 1
    # On the purchase the dated figure also drives the resizing for costs: 1000 x (1 - 50 bp) x 50 bp.
    bought = one_trip(dated([np.nan, 50.0, np.nan, np.nan]))
    sell = (1000.0 * (1 - 50e-4) / 100.0) * 110.0 * 5e-4
    assert bought.costs["spread_slippage_impact"] == pytest.approx(1000.0 * (1 - 50e-4) * 50e-4 + sell, abs=1e-9)
    # Slippage, fees and the absolute (tick) spread are still charged on top of the dated half-spread.
    model = CostModel(fee_bps=2.0, half_spread_bps=5.0, slippage_bps=1.0, half_spread_abs=0.01)
    a, b = one_trip(model=model), one_trip(dated([np.nan, np.nan, 50.0, np.nan]), model=model)
    assert b.costs["fees"] == pytest.approx(a.costs["fees"], abs=1e-12)
    sold = a.weights["A"].iloc[1] * a.equity.iloc[1] * 1.1          # the position bought on bar 1, worth 10 % more on bar 2
    assert b.costs["spread_slippage_impact"] - a.costs["spread_slippage_impact"] == pytest.approx(sold * 45e-4, rel=1e-9)


def test_a_missing_figure_falls_back_to_the_static_one_for_that_bar_and_instrument_only():
    static = one_trip()
    # NaN on both trade bars (figures only on bars with no trade): exactly the static run.
    holes = one_trip(dated([80.0, np.nan, np.nan, 80.0]))
    pd.testing.assert_series_equal(holes.equity, static.equity, check_exact=True)
    assert holes.costs == static.costs and holes.meta["trades_at_dated_half_spread"] == 0
    # A figure on one trade bar and a hole on the other: only the bar with the figure changes.
    half = one_trip(dated([np.nan, 20.0, np.nan, np.nan]))
    sell = (1000.0 * (1 - 20e-4) / 100.0) * 110.0 * 5e-4                               # the sale is charged the static 5 bp
    assert half.costs["spread_slippage_impact"] == pytest.approx(1000.0 * (1 - 20e-4) * 20e-4 + sell, abs=1e-9)


def two_instruments(spreads):
    """A and B each half the account, bought on bar 1 at 100 and sold on bar 2 at 110 (A) and 90 (B)."""
    prices = pd.DataFrame({"A": [100.0, 100.0, 110.0, 110.0], "B": [100.0, 100.0, 90.0, 90.0]}, index=DAYS)
    weights = pd.DataFrame({"A": [0.0, 0.5, 0.0, 0.0], "B": [0.0, 0.5, 0.0, 0.0]}, index=DAYS)
    return run_weights(prices, weights, {"A": STATIC, "B": CostModel(half_spread_bps=5.0)}, capital=1000.0, lag=0, spreads=spreads)


def test_only_the_instrument_with_dated_figures_changes():
    static = two_instruments(None)
    mixed = two_instruments(pd.DataFrame({"A": [np.nan, np.nan, 50.0, np.nan]}, index=DAYS))    # B has no column at all
    a_sold = 500.0 * (1 - 5e-4) / 100.0 * 110.0                                                    # A's position at the sale
    b_sold = 500.0 * (1 - 5e-4) / 100.0 * 90.0
    assert static.costs["spread_slippage_impact"] == pytest.approx(1000.0 * (1 - 5e-4) * 5e-4 + (a_sold + b_sold) * 5e-4, abs=1e-9)
    assert mixed.costs["spread_slippage_impact"] - static.costs["spread_slippage_impact"] == pytest.approx(a_sold * 45e-4, abs=1e-9)
    assert mixed.meta["trades_at_dated_half_spread"] == 1
    # The same holds when B's column is there but empty.
    also = two_instruments(pd.DataFrame({"A": [np.nan, np.nan, 50.0, np.nan], "B": np.nan}, index=DAYS))
    assert also.costs == mixed.costs


def test_a_wide_spread_on_a_bar_with_no_trade_costs_nothing():
    static = one_trip()
    quiet = one_trip(dated([5000.0, np.nan, np.nan, 5000.0]))       # 50 % half-spreads on bars 0 and 3: nothing traded there
    pd.testing.assert_series_equal(quiet.equity, static.equity, check_exact=True)
    assert quiet.costs == static.costs


def test_a_figure_is_used_on_its_own_bar_only_never_carried_forward_or_back():
    shifted = pd.DataFrame({"A": [50.0, 50.0]}, index=[DAYS[1] - pd.Timedelta(hours=1), DAYS[2] + pd.Timedelta(hours=1)])
    off_bar = one_trip(pd.concat([dated([7.0, np.nan, np.nan, 7.0]), shifted]).sort_index())   # figures just before and just after the trade bars
    static = one_trip()
    assert off_bar.costs == static.costs
    with pytest.raises(ValueError, match=">= 0"):
        one_trip(dated([np.nan, -1.0, np.nan, np.nan]))
    with pytest.raises(ValueError, match="share no bar"):
        one_trip(pd.DataFrame({"A": [5.0] * 4}, index=DAYS.tz_localize(None)))         # a naive index matches nothing


# ---- through Lab: an adapter that publishes dated half-spreads next to one that does not ---------------------------
BARS = pd.DataFrame({"open": 100.0, "high": 120.0, "low": 90.0, "close": [100.0, 100.0, 110.0, 110.0], "volume": 1e9}, index=DAYS)


class _Plain(adapter_base.MarketAdapter):
    id, name, market_types = "plainfake", "Plain", (MarketType.EQUITY,)

    def list_instruments(self, **f):
        return [self.instrument("P")]

    def instrument(self, symbol):
        return Instrument(self.id, symbol, MarketType.EQUITY)

    def fetch(self, symbol, kind, start, end, interval):
        return BARS.copy()

    def cost_model(self, instrument):
        return CostModel(half_spread_bps=5.0)


class _Dated(_Plain):
    id, name = "datedfake", "Dated"
    calls: list = []

    def half_spreads(self, symbols, index):
        type(self).calls.append(list(symbols))
        # 50 bp on bar 1 for D1; D2 has a figure only on bar 3; and a stray row off the panel's bars that must be dropped.
        out = pd.DataFrame({"D1": [np.nan, 50.0, np.nan, np.nan], "D2": [np.nan, np.nan, np.nan, 30.0]}, index=index)
        stray = pd.DataFrame({"D1": [99.0], "D2": [99.0]}, index=[index[1] + pd.Timedelta(hours=6)])
        return pd.concat([out, stray]).sort_index()[list(symbols)]


@pytest.fixture
def lab(monkeypatch, tmp_path):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(adapter_base, "_ADAPTERS", {"plainfake": _Plain, "datedfake": _Dated})
    monkeypatch.setattr(adapter_base, "_INSTANCES", {})
    monkeypatch.setattr(adapter_base, "_loaded", True)
    monkeypatch.setattr(adapter_base, "_IMPORT_ERRORS", {})
    monkeypatch.setattr(_Dated, "calls", [])
    return Lab(db_path=str(tmp_path / "x.sqlite"))


def test_backtest_inputs_carry_the_dated_figures_aligned_to_the_panel(lab):
    ids = ["plainfake:P", "datedfake:D1", "datedfake:D2"]
    data = lab.backtest_inputs(ids, "2001-03-01", "2001-03-05", "1d")
    assert _Dated.calls == [["D1", "D2"]]                                               # one call per adapter, with its bare symbols
    expected = pd.DataFrame({"plainfake:P": np.nan, "datedfake:D1": [np.nan, 50.0, np.nan, np.nan],
                             "datedfake:D2": [np.nan, np.nan, np.nan, 30.0]}, index=data.prices.index)
    pd.testing.assert_frame_equal(data.spreads, expected)
    assert list(data.spreads.columns) == list(data.prices.columns) and data.spreads.index.equals(data.prices.index)
    cut = data.head(2)
    assert cut.spreads.index.equals(cut.prices.index) and len(cut.spreads) == 2
    pd.testing.assert_frame_equal(cut.spreads, expected.iloc[:2])
    # No adapter with the hook: no frame at all, exactly as before.
    assert lab.backtest_inputs(["plainfake:P"], "2001-03-01", "2001-03-05", "1d").spreads is None
    # A cost model the caller supplies keeps its own figures: a frictionless comparison stays frictionless.
    assert lab.backtest_inputs(ids, "2001-03-01", "2001-03-05", "1d", costs=CostModel()).spreads is None
    own = lab.backtest_inputs(ids, "2001-03-01", "2001-03-05", "1d", costs={"datedfake:D1": CostModel(half_spread_bps=1.0)})
    assert own.spreads["datedfake:D1"].isna().all() and own.spreads["datedfake:D2"].iloc[3] == 30.0


def test_lab_backtest_charges_the_dated_figure(lab):
    ids = ["plainfake:P", "datedfake:D1"]
    res = lab.backtest("buy_and_hold", ids, "2001-03-01", "2001-03-05", "1d", capital=1000.0)
    # buy_and_hold sets half and half on bar 0, traded at the close of bar 1: P at 5 bp, D1 at that bar's 50 bp.
    k = 0.5 * 5e-4 + 0.5 * 50e-4
    assert res.costs["spread_slippage_impact"] == pytest.approx(1000.0 * (1 - k) * k, abs=1e-9)
    assert res.meta["trades_at_dated_half_spread"] == 1 and res.n_trades == 2
    plain = lab.backtest("buy_and_hold", ["plainfake:P", "plainfake:Q"], "2001-03-01", "2001-03-05", "1d", capital=1000.0)
    assert plain.costs["spread_slippage_impact"] == pytest.approx(1000.0 * (1 - 5e-4) * 5e-4, abs=1e-9)
    assert "trades_at_dated_half_spread" not in plain.meta
    # A walk-forward or paper step works on a cut of the inputs: the cut charges the same figure on the same bar.
    data = lab.backtest_inputs(ids, "2001-03-01", "2001-03-05", "1d")
    weights = pd.DataFrame(np.nan, index=data.prices.index, columns=ids)
    weights.iloc[0] = 0.5
    short = data.head(3).run(weights.iloc[:3], "buy_and_hold", {}, capital=1000.0)
    assert short.costs["spread_slippage_impact"] == pytest.approx(1000.0 * (1 - k) * k, abs=1e-9)
