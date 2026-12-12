"""Cboe VIX futures against real contract files and facts of public record. Nothing is mocked."""
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.cboe_vx import held_contract, roll_weights
from mqlab.costs import ZERO
from mqlab.engines.vector import run_weights
from mqlab.types import MarketType
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def vx():
    return adapters.get("cboe_vx")


def day(date):
    return pd.Timestamp(date, tz="UTC")


def test_verify_fetches_real_contract_files_and_the_index(vx):
    result = vx.verify()
    assert result.ok, result.to_dict()
    march, june, vix = result.checks
    assert march["rows"] == 186 and march["first_ts"].startswith("2019-06-24") and march["last_ts"].startswith("2020-03-18")
    assert june["rows"] == 117 and june["first_ts"].startswith("2013-01-02") and vix["rows"] == 253


def test_contract_bars_are_canonical_and_end_on_the_final_settlement(vx):
    h0 = vx.history("VX_2020-03-18", "bars", "2019-01-01", "2020-04-01", "1d")
    assert_canonical_bars(h0, min_rows=186)
    assert h0.loc[day("2020-03-16"), "close"] == pytest.approx(72.625)        # official settlement on the day VIX closed at its record
    assert h0.index[-1] == day("2020-03-18") and h0["close"].iloc[-1] == pytest.approx(69.76)   # final (special opening quotation) settlement
    assert h0.loc[day("2020-03-16"), "volume"] == 73205 and h0.loc[day("2020-03-16"), "open_interest"] == 75724
    untraded = h0[~h0["traded"]]
    assert len(untraded) > 0 and (untraded[["open", "high", "low"]].sub(untraded["close"], axis=0) == 0).all().all()   # no invented range


def test_files_from_before_settlements_were_published_fall_back_to_the_last_trade_and_say_so(vx):
    m3 = vx.history("VX_2013-06-19", "bars", "2013-01-01", "2013-07-01", "1d")
    assert len(m3) == 117 and not m3.loc[day("2013-01-02"), "official_settle"] and m3.loc[day("2013-01-02"), "close"] == pytest.approx(20.44)
    assert m3.loc[day("2013-05-20"), "official_settle"] and m3.loc[day("2013-05-20"), "close"] == pytest.approx(15.10)


def test_vix_index_matches_public_record(vx):
    vix = vx.history("VIX", "bars", "2018-01-01", "2021-01-01", "1d")
    assert vix.loc[day("2020-03-16"), "close"] == pytest.approx(82.69)        # the all-time closing high
    assert vix.loc[day("2018-02-05"), "close"] == pytest.approx(37.32)        # "Volmageddon"
    assert not vx.instrument("VIX").tradable


def test_final_settlements_converge_to_the_spot_index(vx):
    """Independent structural check: each contract's final settlement is a special opening quotation of VIX on expiry morning."""
    vix = vx.history("VIX", "bars", "2019-01-01", "2020-01-01", "1d")
    gaps = []
    for symbol in vx.contract_symbols("2019-01-01", "2020-01-01"):
        bars = vx.history(symbol, "bars", "2018-01-01", "2020-01-01", "1d")
        expiry = bars.index[-1]
        assert expiry == day(symbol[3:])
        gaps.append(abs(bars["close"].iloc[-1] / vix.loc[expiry, "open"] - 1))
    # Observed for the twelve 2019 expiries: mean gap 2.5 %, largest 8.1 % (August). The opening quotation is not the index's first print,
    # so a few percent is expected; a parsing or alignment error would show up as tens of percent.
    assert len(gaps) == 12 and max(gaps) < 0.10 and sum(gaps) / len(gaps) < 0.04, gaps


def test_instrument_metadata_and_costs(vx):
    inst = vx.instrument("VX_2020-03-18")
    assert (inst.market_type, inst.multiplier, inst.tick_size, inst.expiry, inst.settlement) == (MarketType.FUTURE, 1000.0, 0.05, "2020-03-18", "cash")
    assert inst.meta["monthly"] and inst.meta["cboe_code"].endswith("H0")
    cost = vx.cost_model(inst)
    assert cost.fee(20.0, 1000.0) == pytest.approx(2.40)                      # one contract (1000 price units): $2.40 of fees
    assert cost.execution_frac(price=20.0) * 20.0 * 1000.0 == pytest.approx(25.0)   # plus half a tick: $25 a contract, whatever the price
    assert cost.execution_frac(price=10.0) == pytest.approx(2 * cost.execution_frac(price=20.0))
    monthly = vx.contract_symbols("2020-01-01", "2021-01-01")
    assert len(monthly) == 12 and len(vx.contract_symbols("2020-01-01", "2021-01-01", monthly_only=False)) > 40
    with pytest.raises(KeyError):
        vx.instrument("VX_2020-03-19")


def test_roll_schedule_uses_only_the_calendar_and_rolls_before_expiry(vx, lab):
    symbols = vx.contract_symbols("2020-01-01", "2020-07-01")
    closes = lab.panel([f"cboe_vx:{s}" for s in symbols], "2019-06-01", "2020-06-01", "1d")
    days = closes.index[closes.index >= day("2020-01-02")]
    held = held_contract(days, symbols, roll_days=5)
    by_day = dict(zip(days, held))
    assert by_day[day("2020-03-10")] == "VX_2020-03-18" and by_day[day("2020-03-11")] == "VX_2020-04-15"     # 5 trading days before 18 March
    assert held_contract(days[:40], symbols, roll_days=5) == held[:40]                                        # the future does not change the past


def test_short_front_month_through_february_2018_with_explicit_rolls_and_settlement(vx, lab):
    symbols = vx.contract_symbols("2018-01-01", "2018-06-01")
    ids = [f"cboe_vx:{s}" for s in symbols]
    closes = lab.panel(ids, "2017-06-01", "2018-04-01", "1d")
    closes = closes[closes.index >= day("2018-01-02")]
    volumes = lab.panel(ids, "2017-06-01", "2018-04-01", "1d", "volume").reindex(closes.index)
    instruments = {i: vx.instrument(i.split(":", 1)[1]) for i in ids}
    models = {i: vx.cost_model(inst) for i, inst in instruments.items()}
    mult = {i: inst.multiplier for i, inst in instruments.items()}
    rolled = run_weights(closes, roll_weights(closes.index, symbols, -0.25), models, volumes=volumes, multipliers=mult, capital=1_000_000.0, lag=1)
    front_move = closes.loc[day("2018-02-05"), "cboe_vx:VX_2018-02-14"] / closes.loc[day("2018-02-02"), "cboe_vx:VX_2018-02-14"] - 1
    assert front_move > 0.9                                                    # the February future roughly doubled in one session
    assert rolled.returns.loc[day("2018-02-05")] == pytest.approx(-0.25 * front_move, rel=0.2)   # a quarter-sized short: about -25 % that day
    assert rolled.costs["fees"] > 0 and rolled.metrics["unfilled_turnover"] == 0.0 and rolled.meta["positions_settled_at_series_end"] == 0
    held_to_expiry = run_weights(closes, roll_weights(closes.index, symbols, -0.25, roll_days=0), ZERO, capital=1_000_000.0, lag=1)
    assert held_to_expiry.meta["positions_settled_at_series_end"] >= 2         # with no early roll, contracts cash-settle at the final settlement


def test_continuous_series_is_a_chained_signal_not_a_tradable(vx):
    vx1 = vx.history("VX1", "bars", "2020-01-01", "2020-07-01", "1d")
    assert not vx.instrument("VX1").tradable and len(vx1) > 120
    # Inside a holding period the chained series moves exactly like the held contract.
    h0 = vx.history("VX_2020-03-18", "bars", "2019-01-01", "2020-04-01", "1d")["close"]
    window = vx1[vx1["held_contract"] == "VX_2020-03-18"].index
    assert len(window) > 10
    chained = vx1.loc[window, "close"].pct_change().dropna()
    pd.testing.assert_series_equal(chained, h0.loc[window].pct_change().dropna(), check_names=False, rtol=1e-9)
