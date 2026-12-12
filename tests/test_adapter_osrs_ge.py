"""Old School RuneScape Grand Exchange against the real OSRS Wiki prices API. Nothing here is mocked.

The source keeps a rolling year of daily buckets, so the fixed windows below (mid/late 2026) age out about a year
after they were written and then need moving forward; that is a property of the source, stated in the adapter.
"""
import pandas as pd
import pytest

from mqlab import adapters
from mqlab.adapters.osrs_ge import TAX_CAP_GP, ge_tax, ge_tax_rate
from mqlab.http import Http
from tests.conftest import assert_canonical_bars

pytestmark = pytest.mark.live

WHIP, NATURE, RUNITE_BAR, BOND, TBOW = "4151", "561", "2363", "13190", "20997"


@pytest.fixture(scope="module")
def adapter():
    return adapters.get("osrs_ge")


def test_verify_fetches_real_history(adapter):
    result = adapter.verify()
    assert result.ok, result.to_dict()
    bars, quotes = result.checks
    assert bars["rows"] == 153 and bars["first_ts"].startswith("2026-06-01") and bars["last_ts"].startswith("2026-10-31")
    assert quotes["rows"] == 92 and quotes["first_ts"].startswith("2026-08-01") and quotes["last_ts"].startswith("2026-10-31")


def test_daily_bars_are_complete_and_follow_the_documented_rule(adapter):
    df = adapter.history(WHIP, "bars", "2026-07-01", "2026-10-01", "1d")
    assert_canonical_bars(df, min_rows=92)
    assert len(df) == 92 and (df.index.to_series().diff().dropna() == pd.Timedelta("1D")).all()        # no gaps, no duplicates
    assert df.index[0] == pd.Timestamp("2026-07-01", tz="UTC") and df.index[-1] == pd.Timestamp("2026-09-30", tz="UTC")   # end is exclusive
    mid = (df["avg_high_price"] + df["avg_low_price"]) / 2
    assert (df["open"] == df["close"]).all() and (df["close"] - mid).abs().max() < 1e-6                # no true open/close: both are the mid
    assert (df["high"] == df[["avg_high_price", "avg_low_price"]].max(axis=1)).all()
    assert (df["low"] == df[["avg_high_price", "avg_low_price"]].min(axis=1)).all()
    assert (df["volume"] == df["high_volume"] + df["low_volume"]).all() and (df["volume"] > 0).all()
    assert 300_000 < df["close"].min() and df["close"].max() < 5_000_000                               # an abyssal whip costs around a million gp


def test_quotes_are_two_sided_and_bid_is_below_ask_on_average(adapter):
    for item in (WHIP, NATURE, RUNITE_BAR, TBOW):
        q = adapter.history(item, "quotes", "2026-07-01", "2026-10-01", "1d")
        assert len(q) == 92 and {"bid", "ask", "bid_volume", "ask_volume"} <= set(q.columns)
        assert q["bid"].mean() < q["ask"].mean() and (q["bid"] <= q["ask"]).mean() > 0.85, item         # instant-sell below instant-buy
        assert (q["bid_volume"] > 0).all() and (q["ask_volume"] > 0).all()
    bars = adapter.history(WHIP, "bars", "2026-07-01", "2026-10-01", "1d")
    quotes = adapter.history(WHIP, "quotes", "2026-07-01", "2026-10-01", "1d")
    assert (bars["avg_high_price"] == quotes["ask"]).all() and (bars["avg_low_price"] == quotes["bid"]).all()


def test_intraday_window_is_the_documented_rolling_depth(adapter):
    """6-hour buckets: the last 365 from v1 (about 91 days), or 120 from v2 if v1 has been retired. Completed buckets only."""
    df = adapter.fetch(WHIP, adapters.base.DataKind.BARS, None, None, "6h")
    assert len(df) in range(100, 366)
    assert (df.index.to_series().diff().dropna() % pd.Timedelta("6h") == pd.Timedelta(0)).all()
    assert df.index[-1] + pd.Timedelta("6h") <= pd.Timestamp.now(tz="UTC")
    assert adapter.annualization("6h") == 365.0 * 4


def test_prices_agree_with_the_official_jagex_guide_price(adapter):
    """Independent source: Jagex's own Grand Exchange database (daily guide price, last 180 days). The wiki mid of the
    instant-buy and instant-sell averages must track it day by day."""
    official = Http(min_interval_s=1.0)
    for item, median_tol, max_tol in ((RUNITE_BAR, 0.005, 0.03), (NATURE, 0.015, 0.08), (TBOW, 0.01, 0.08)):
        daily = official.get_json(f"https://secure.runescape.com/m=itemdb_oldschool/api/graph/{item}.json")["daily"]
        guide = pd.Series({pd.Timestamp(int(k), unit="ms", tz="UTC"): float(v) for k, v in daily.items()}).sort_index()
        ours = adapter.fetch(item, adapters.base.DataKind.BARS, guide.index[0], None, "1d")["close"]
        joined = pd.concat([ours, guide], axis=1, keys=["wiki_mid", "jagex_guide"]).dropna()
        gap = (joined["wiki_mid"] / joined["jagex_guide"] - 1).abs()
        assert len(joined) >= 150, len(joined)
        assert gap.median() < median_tol and gap.max() < max_tol, (item, gap.median(), gap.max())


def test_instrument_metadata_and_tax_rules_are_the_games(adapter):
    whip = adapter.instrument(WHIP)
    assert (whip.name, whip.quote, whip.market_type.value) == ("Abyssal whip", "GP", "virtual_economy")
    assert whip.meta["buy_limit_4h"] == 70 and whip.meta["members"] is True and whip.meta["high_alch"] == 72000
    assert not whip.meta["tax_exempt"] and "open = close" in whip.meta["bars"]
    assert adapter.instrument(BOND).meta["tax_exempt"] and adapter.instrument("379").name == "Lobster" and adapter.instrument("379").meta["tax_exempt"]
    assert len(adapter.list_instruments()) >= 15 and len(adapter.list_instruments(all=True)) > 4000
    # The tax schedule, with the worked examples from Jagex's own announcement of the 1 % tax (9 December 2021).
    assert (ge_tax_rate("2021-12-08"), ge_tax_rate("2021-12-09"), ge_tax_rate("2025-05-28"), ge_tax_rate("2025-05-29")) == (0.0, 0.01, 0.01, 0.02)
    assert ge_tax(975, "2023-01-01") == 9 and ge_tax(870_000_000, "2023-01-01") == TAX_CAP_GP == 5_000_000 and ge_tax(29, "2023-01-01") == 0
    assert ge_tax(99, "2023-01-01") == 0 and ge_tax(100, "2023-01-01") == 1                           # under 100 gp was free at 1 %
    assert ge_tax(49, "2026-01-01") == 0 and ge_tax(50, "2026-01-01") == 1 and ge_tax(1_000_000, "2026-01-01") == 20_000   # under 50 gp at 2 %
    assert ge_tax(250_000_000, "2026-01-01") == 5_000_000 == ge_tax(2_000_000_000, "2026-01-01") and ge_tax(10_000_000, "2026-01-01", exempt=True) == 0
    cost = adapter.cost_model(whip)
    assert cost.fee(1_000_000, 10) == 100_000                                 # half of the 2 % tax per side: a round trip pays the full 20k per whip
    bond = adapter.instrument(BOND)                                          # tax-exempt, but 10 % to make a bought bond tradeable again
    assert adapter.sell_cost(bond, 10_000_000) == 1_000_000 and adapter.cost_model(bond).fee(10_000_000, 10) == 5_000_000
    assert adapter.sell_cost(whip, 1_000_000, "2026-01-01") == 20_000 and adapter.sell_cost(adapter.instrument("379"), 200) == 0
    assert 20 < cost.half_spread_bps < 300 and cost.sources and "2025-05-29" in cost.notes            # spread measured from real quotes
    stats = adapter.daily_stats(WHIP)
    assert cost.max_participation == pytest.approx(min(0.10, 6 * 70 / stats["max_daily_volume"]))     # the buy limit as a share of volume
    nature = adapter.cost_model(adapter.instrument(NATURE))
    assert nature.max_participation < 0.01                                    # 18,000 runes per 4 hours is tiny next to tens of millions traded


def test_backtest_runs_on_real_data_and_tax_spread_and_buy_limit_bite(lab, adapter):
    from mqlab.costs import ZERO
    ids = [f"osrs_ge:{i}" for i in (WHIP, RUNITE_BAR, NATURE)]
    args = dict(start="2026-03-01", end="2026-11-01", interval="1d", params={"lookback": 20, "entry_z": 1.5, "allow_short": False}, capital=100_000_000.0)
    net = lab.backtest("mean_reversion", ids, **args)
    free = lab.backtest("mean_reversion", ids, costs=ZERO, liquidity=False, **args)
    assert net.metrics["n_periods"] == 244 and net.n_trades > 20
    assert net.costs["fees"] > 0 and net.costs["spread_slippage_impact"] > 0 and net.equity.iloc[-1] < free.equity.iloc[-1]
    assert net.meta["periods_per_year"] == 365.0 and net.meta["liquidity_constrained"] and (net.weights.to_numpy() >= -1e-12).all()   # long only
    assert net.metrics["unfilled_turnover"] > 0                               # the buy limit left some of the rune orders unfilled
    closes = lab.panel(ids, start=args["start"], end=args["end"], interval="1d")
    bought = (net.weights.mul(net.equity, axis=0) / closes).diff().clip(lower=0.0)
    for item, col in zip((WHIP, RUNITE_BAR, NATURE), ids):                    # never more than 6 x the 4-hour limit in one day
        assert bought[col].max() <= 6 * adapter.instrument(item).meta["buy_limit_4h"] * 1.001, col
    assert len(net.meta["data_manifests"]) == 3 and all(m["sha256"] for m in net.meta["data_manifests"])
