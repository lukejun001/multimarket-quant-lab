"""A research universe whose members come and go (an index's members on each date, like CRSP's S&P 500 since 1996):
about a third of its instruments can never be quoted again and have prices only inside their membership window. Served
by a fake adapter registered as `crsp` for the test (synthetic bars, dated half-spreads, licensed-looking ids), it must
go through the scheduled research loop and forward tests honestly: the live probe and the quote sample use the members
that still trade, promotion needs at least one of them, a forward step gives the others no weight and asks no quote for
them, the yearly cost estimate charges the dated spreads, the judge measures market exposure against what could be
traded on each bar, the luck bar counts decades of out-of-sample years and the same companies under other ids, and a
hosted model is told how the columns behave without ever seeing an id. Offline."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from mqlab import Lab, adapters, cli, pipeline, settings
from mqlab.adapters import base
from mqlab.api import BacktestInputs
from mqlab.costs import CostModel
from mqlab.engines import vector
from mqlab.experiments import behaviour, literature, novelty, proposers, workflow
from mqlab.experiments.workflow import Trial
from mqlab.types import DataKind, Instrument, MarketType

LIVE = [f"crsp:{10000 + k}" for k in range(20)]           # members at the end: quotable (six of them joined in 2021)
DEAD = [f"crsp:{10020 + k}" for k in range(10)]           # left the index before the end: never quotable again
PIT = LIVE + DEAD                                          # listed with the live members first
WIDE = [f"crsp:{20000 + k}" for k in range(1150)]          # the real size: 500 live members first, then 650 former ones
TODAY = pd.Timestamp.now(tz="UTC").normalize()
IDS = re.compile(r"crsp:\d+")


def _sym(instrument_id: str) -> str:
    return instrument_id.split(":", 1)[1]


def _utc(value) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


class _FakePit(base.MarketAdapter):
    """Like the CRSP adapter with its point-in-time universe: bars only inside each membership window, live members
    quotable (their quotes come from a live source), the rest not; dated half-spreads (40 bp before 2021, 1 bp after)
    and a static, recent 1.5 bp in the cost model."""
    id = "crsp"
    name = "fake point-in-time index members"
    market_types = (MarketType.EQUITY,)
    kinds = (DataKind.BARS,)
    intervals = ("1d",)
    backtest_only = False
    research_universes = {
        "sp500_pit": {"symbols": [_sym(i) for i in PIT], "interval": "1d", "start": "1996-01-01", "end": None, "market_type": "equity",
                      "membership": "point_in_time", "description": "synthetic index members over time"},
        "wide_pit": {"instruments": WIDE, "interval": "1d", "start": "1996-01-01", "end": None, "market_type": "equity", "membership": "point_in_time"},
    }
    replication_universes: dict = {}

    def __init__(self):
        self.asked, self.fetched, self.histories = [], [], []
        self.last_day, self.quotes_live, self.zombie = TODAY - pd.Timedelta(days=1), True, None
        self._frames: dict = {}

    def quotable(self, symbol):
        n = int(symbol)
        return n < 10020 or 20000 <= n < 20500

    def _window(self, n: int) -> tuple[pd.Timestamp, pd.Timestamp]:
        if self.quotable(str(n)) or str(n) == self.zombie:
            return pd.Timestamp("2021-01-04" if 10014 <= n < 10020 else "2019-01-01"), self.last_day.tz_localize(None)
        if n < 10030:
            return pd.Timestamp("2019-01-01" if n % 2 else "2020-01-02"), pd.Timestamp("2021-06-30") + pd.DateOffset(months=n - 10020)
        return pd.Timestamp("2019-01-01"), pd.Timestamp("2020-12-31")

    def frame(self, symbol) -> pd.DataFrame:
        key = (symbol, self.last_day, self.zombie)
        if key not in self._frames:
            start, end = self._window(int(symbol))
            index = pd.bdate_range(start, end, tz="UTC", name="ts")
            close = 50.0 * np.cumprod(1.0 + np.random.default_rng(int(symbol)).normal(0.0004, 0.015, len(index)))
            self._frames[key] = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": 1e6}, index=index)
        return self._frames[key]

    def _slice(self, symbol, start, end) -> pd.DataFrame:
        df = self.frame(symbol)
        if start is not None:
            df = df[df.index >= _utc(start).normalize()]
        if end is not None:
            df = df[df.index < _utc(end)]
        return df.copy()

    def fetch(self, symbol, kind, start, end, interval):
        self.fetched.append(symbol)
        return self._slice(symbol, start, end)

    def history(self, symbol, kind=DataKind.BARS, start=None, end=None, interval="1d", refresh=False):
        self.histories.append(symbol)
        df = self._slice(symbol, start, end)
        df.attrs["manifest"] = {"adapter": self.id, "symbol": symbol}
        return df

    def live_quote(self, symbol):
        assert self.quotable(symbol), f"a live quote was asked for {symbol}, which has none"
        self.asked.append(symbol)
        if not self.quotes_live:
            return {"bid": 0.0, "ask": 0.0, "ts": "now", "source": "last_bar"}
        return {"bid": 99.0, "ask": 101.0, "ts": "now", "source": "book"}

    def half_spreads(self, symbols, index):
        out = pd.DataFrame(np.nan, index=index, columns=list(symbols))
        for s in symbols:
            on = index.isin(self.frame(s).index)
            out.loc[on, s] = np.where(index[on] < pd.Timestamp("2021-01-01", tz="UTC"), 40.0, 1.0)
        return out

    def instrument(self, symbol):
        return Instrument(adapter=self.id, symbol=str(symbol), market_type=MarketType.EQUITY, meta={"licensed": True})

    def list_instruments(self, **_):
        return [self.instrument(_sym(i)) for i in PIT]

    def cost_model(self, instrument):
        return CostModel(half_spread_bps=1.5, slippage_bps=0.5)


@pytest.fixture
def fake(monkeypatch):
    adapters.load_all()
    venue = _FakePit()
    monkeypatch.setitem(base._ADAPTERS, "crsp", _FakePit)
    monkeypatch.setitem(base._INSTANCES, "crsp", venue)
    return venue


@pytest.fixture
def lab(tmp_path, monkeypatch, fake):
    monkeypatch.setenv("MQLAB_PAPER_DIR", str(tmp_path / "paper"))
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MQLAB_RESEARCH_HORIZON", "any")
    monkeypatch.setenv("MQLAB_RESEARCH_TESTABLE_ONLY", "true")
    monkeypatch.setattr(workflow, "_CRSP_RECHECK_S", 0.0)
    lab = Lab(db_path=str(tmp_path / "experiments.sqlite"))
    yield lab
    lab.db.close()


# ---- 1. open for research: the probe, the quote sample, the cost of a move -------------------------------------------
def test_the_universe_is_open_for_research_when_its_live_members_have_fresh_bars_and_live_quotes(lab, fake):
    kept, left_out = pipeline.research_universes(lab, ["crsp"], "crsp/sp500_pit", refresh=True)
    assert list(kept) == ["crsp/sp500_pit"] and left_out == []
    u = kept["crsp/sp500_pit"]
    assert u["instruments"] == PIT and u["membership"] == "point_in_time" and u["quotable_members"] == 20 and u["licensed"] and u["dated_spreads"]
    assert fake.fetched == [_sym(LIVE[0])]                                    # one bar request, whatever the size
    assert sorted(fake.asked) == sorted(_sym(i) for i in LIVE)                # quotes on the live members only
    fake.fetched.clear()
    assert pipeline.probe_universe(lab, {**u, "instruments": DEAD + LIVE}) == ""   # former members listed first: still the first live one
    assert fake.fetched == [_sym(LIVE[0])]


def test_the_universe_is_left_out_with_the_reason_when_bars_are_stale_or_quotes_are_not_live(lab, fake):
    fake.last_day = TODAY - pd.Timedelta(days=20)
    kept, left_out = pipeline.research_universes(lab, ["crsp"], "crsp/sp500_pit", refresh=True)
    assert kept == {} and left_out[0]["reason"].startswith(f"not testable end to end today: no recent 1d bars for {LIVE[0]}")
    fake.last_day, fake.quotes_live = TODAY - pd.Timedelta(days=1), False
    kept, left_out = pipeline.research_universes(lab, ["crsp"], "crsp/sp500_pit", refresh=True)
    assert kept == {} and f"no live two-sided quote for {LIVE[0][:-2]}" in left_out[0]["reason"]      # one of the live members
    assert pipeline.probe_universe(lab, {**workflow.available_universes(["crsp"])["crsp/sp500_pit"], "instruments": DEAD}).startswith("no recent 1d bars")


def test_a_universe_of_1150_is_sampled_among_its_quotable_members_and_costed_at_todays_spread(lab, fake):
    sample = pipeline._quote_sample(WIDE)
    assert len(sample) == 12 == len(set(sample)) and all(fake.quotable(_sym(i)) for i in sample)
    assert max(int(_sym(i)) for i in sample) > 20400                           # spread over all 500 live members
    assert pipeline._waiting_for_market(WIDE) == "" and len(fake.asked) == 12  # twelve requests, not 1,150
    fake.fetched.clear()
    ratio = pipeline.cost_to_move(lab, {"instruments": WIDE, "interval": "1d"})
    assert len(fake.fetched) == 5 and all(fake.quotable(s) for s in fake.fetched)
    size, model, ratios = float(settings.get("costs", "account_size")), CostModel(half_spread_bps=1.5, slippage_bps=0.5), []
    for s in fake.fetched:                                                     # the static, recent 1.5 bp: not the dated 40 bp of the early years
        close = fake.frame(s)["close"].tail(400)
        price = float(close.iloc[-1])
        ratios.append(2.0 * (model.fee(price, size / price) / size + 2.0 / 1e4) / float(close.pct_change().abs().median()))
    assert ratio == pytest.approx(float(np.median(ratios)))


def test_the_costs_command_quotes_a_sample_of_live_members(lab, fake, monkeypatch):
    wide = workflow.available_universes(["crsp"])["crsp/wide_pit"]
    monkeypatch.setattr(pipeline, "research_universes", lambda lab_, adapter_ids=None, universe=None, refresh=False: ({"crsp/wide_pit": wide}, []))
    rows = pipeline.costs(lab)["per_trade"]
    assert len(rows) == 12 and all(fake.quotable(_sym(i)) and row["half_spread_bps"] == 1.5 for i, row in rows.items()) and len(fake.asked) == 12


def test_the_universes_command_shows_a_universe_of_hundreds_as_a_count(lab, fake, monkeypatch, capsys):
    wide = workflow.available_universes(["crsp"])["crsp/wide_pit"]
    stocks = {"instruments": [f"alpaca:S{k}@2015" for k in range(502)], "interval": "1d", "start": "2016-01-01"}
    small = {"instruments": ["alpaca:SPY", "alpaca:QQQ"], "interval": "1d", "start": "2016-01-01"}
    monkeypatch.setattr(pipeline, "research_universes", lambda lab_, refresh=False: ({"crsp/wide_pit": wide, "alpaca/sp500_2015": stocks,
                                                                                     "alpaca/pair": small}, []))
    assert cli.main(["universes"]) == 0
    out = capsys.readouterr().out
    assert not IDS.search(out) and "1150 instruments (licensed ids, not shown)" in out and '"can_be_quoted": 500' in out
    assert "502 instruments, for example alpaca:S0@2015" in out and '"alpaca:QQQ"' in out and len(out.splitlines()) < 40


# ---- 2. promotion and forward steps ---------------------------------------------------------------------------------
def _idea(lab, instruments, title, verdict="promising"):
    spec = {"instruments": instruments, "strategy": "ts_momentum", "grid": {"lookback": [20]}, "interval": "1d", "start": "2019-01-01", "end": None}
    hid, _ = lab.db.add_hypothesis(source="template", family="trend", market_type="equity", title=title, rationale="r", spec=spec)
    eid = lab.db.add_experiment(hid, engine="vector", fidelity="bars", strategy="ts_momentum", params={"lookback": 20, "allow_short": False},
                                instruments=instruments, interval="1d", start="2019-01-01", end=None, status="ok", meta={"periods_per_year": 252.0})
    lab.db.add_verdict(hid, verdict, "walk-forward Sharpe 1.20", best_experiment_id=eid, n_trials=1)
    return hid


def test_promotion_needs_at_least_one_instrument_with_a_live_quote(lab, fake, monkeypatch):
    from mqlab import portfolio
    monkeypatch.setattr(pipeline, "engine_check", lambda lab_, config, end: {"checked": False, "reason": "not in this test"})
    monkeypatch.setattr(portfolio, "allocate", lambda lab_: {})
    mixed, gone = _idea(lab, PIT, "the whole membership"), _idea(lab, DEAD, "only former members")
    with pytest.raises(ValueError, match=f"idea {gone} cannot be forward-tested: none of its 10 instruments can be quoted live any more"):
        pipeline.promote(lab, [gone])
    out = pipeline.promote(lab, [mixed])                                       # by hand: the gates are recorded, not enforced
    assert [p["hypothesis_id"] for p in out["promoted"]] == [mixed]
    assert lab.db.deployments("active")[0]["config"]["instruments"] == PIT
    bulk = pipeline.promote(lab)                                               # the former members only: skipped with the reason
    assert {"hypothesis_id": gone, "reason": "cannot be forward-tested: none of its 10 instruments can be quoted live any more "
                                             "(no live quotes to fill a paper account on)"} in bulk["skipped"]
    assert len(lab.db.deployments(status=None)) == 1


def test_a_forward_step_gives_no_weight_to_members_without_a_quote_and_asks_none_for_them(lab, fake):
    fake.last_day = TODAY - pd.Timedelta(days=6)                                  # the newest bar is days old (a long weekend)
    fake.zombie = _sym(DEAD[0])                                                    # a former member that still has a price on the last bar
    hid = _idea(lab, PIT, "equal weight on the members")
    did = lab.db.add_deployment(hid, account="idea-pit-1", capital=100_000.0, baseline={},
                                config={"kind": "builtin", "strategy": "equal_weight_rebalanced", "params": {}, "instruments": PIT, "interval": "1d",
                                        "start": "2019-01-01", "end": None, "needs_funding": False, "gross_limit": 1.0, "risk_scale": 1.0})
    step, = pipeline.paper(lab)["steps"]
    assert step["acted"] is True and "error" not in step, step
    assert set(step["target_weights"]) == set(LIVE) and sum(step["target_weights"].values()) == pytest.approx(20 / 21)
    assert set(fake.asked) <= {_sym(i) for i in LIVE}                             # the fake fails the step on any other request
    assert len(fake.histories) == 2 * len(PIT)                                     # closes and volumes: one full download
    assert len(lab.db.paper_marks(did)) == 1

    fake.asked.clear(), fake.fetched.clear()
    fake.histories.clear()
    again, = pipeline.paper(lab)["steps"]                                          # the 15-minute task, no newer bar yet
    assert again["acted"] is False and "no newer completed bar" in again["reason"]
    assert fake.histories == [] and len(fake.fetched) == 3                         # three short requests instead of 60 histories

    fake.last_day = TODAY - pd.Timedelta(days=1)                                   # the next bar has completed
    fake.histories.clear()
    later, = pipeline.paper(lab)["steps"]
    assert later["acted"] is True and later["bar"] > step["bar"] and len(fake.histories) == 2 * len(PIT)
    fake.histories.clear()
    idle, = pipeline.paper(lab)["steps"]                                           # just handled: nothing is downloaded again
    assert idle["acted"] is False and fake.histories == []


def test_a_deployment_on_former_members_only_is_never_stepped(lab, fake):
    hid = _idea(lab, DEAD, "former members")
    lab.db.add_deployment(hid, account="idea-dead-1", capital=100_000.0, baseline={},
                          config={"kind": "builtin", "strategy": "equal_weight_rebalanced", "params": {}, "instruments": DEAD, "interval": "1d",
                                  "start": "2019-01-01", "end": None, "needs_funding": False})
    step, = pipeline.paper(lab)["steps"]
    assert step["acted"] is False and step["reason"].startswith("cannot step: none of its 10 instruments") and fake.histories == []


# ---- 3. the yearly cost estimate behind max_cost_per_year -----------------------------------------------------------
def _single_asset():
    index = pd.date_range("2020-01-01", periods=504, tz="UTC")
    prices = pd.DataFrame({"asset": 100 + np.arange(len(index)) / 10}, index=index)
    data = BacktestInputs(prices, None, None, {"asset": CostModel(fee_bps=5.0, half_spread_bps=5.0)}, {"asset": 1.0}, 252, "1d")
    weights = pd.DataFrame({"asset": ((np.arange(504) // 21) % 2).astype(float)}, index=index)     # the case of test_code_checks
    weights.iloc[30:40] = np.nan
    return data, weights


def test_the_yearly_cost_is_bit_for_bit_unchanged_without_dated_spreads():
    data, weights = _single_asset()
    before = behaviour.describe(weights, data, {"k": 1})
    target = weights.ffill().fillna(0.0)
    change = target.diff()
    change.iloc[0] = target.iloc[0]
    moved = change.abs().where(change.abs() > behaviour.MIN_CHANGE, 0.0)["asset"]
    traded = moved[moved > 1e-9]
    account = float(settings.get("costs", "account_size"))
    old = float(traded.sum()) * data.models["asset"].trade_cost_frac(float(data.prices["asset"].dropna().iloc[-1]), account * float(traded.mean()))
    assert before["cost_per_year"] == round(old / max(504 / 252.0, 1e-9), 5)       # the formula as it was, to the last bit
    data.spreads = data.prices * np.nan                                              # a frame with no figure in it changes nothing
    assert behaviour.describe(weights, data, {"k": 1}) == before


def test_the_yearly_cost_charges_each_trades_own_dated_spread():
    data, weights = _single_asset()
    plain = behaviour.describe(weights, data)["cost_per_year"]
    target = weights.ffill().fillna(0.0)
    trade_bars = np.flatnonzero(target.diff().fillna(target).abs().to_numpy()[:, 0] > 1e-9)
    data.spreads = pd.DataFrame({"asset": np.nan}, index=data.prices.index)
    data.spreads.iloc[trade_bars, 0] = 45.0                                          # wide on the bar a target is SET: not where it trades
    assert behaviour.describe(weights, data)["cost_per_year"] == plain
    data.spreads.iloc[:, 0] = np.nan
    data.spreads.iloc[trade_bars + 1, 0] = 45.0                                      # wide on the bar after, where the engine trades it
    dated = behaviour.describe(weights, data)["cost_per_year"]
    assert dated == pytest.approx(plain + 11.5 * (45.0 - 5.0) / 1e4, abs=1e-5)       # 11.5x turnover a year at 40 bp more a side


def test_a_busy_rule_on_1990s_spreads_is_sent_back_where_todays_spread_would_wave_it_through():
    index = pd.bdate_range("1997-01-01", periods=504, tz="UTC")
    prices = pd.DataFrame({"a": 50.0 + np.arange(504) / 100, "b": 40.0 + np.arange(504) / 100}, index=index)
    data = BacktestInputs(prices, None, None, {c: CostModel(half_spread_bps=1.0) for c in prices}, {c: 1.0 for c in prices}, 252, "1d")
    weekly = ((np.arange(504) // 5) % 2).astype(float)
    weights = pd.DataFrame({"a": weekly * 0.5, "b": (1 - weekly) * 0.5}, index=index)      # rotates half the book every week
    today = behaviour.describe(weights, data)
    assert behaviour.problem([today], 10, 0.25) == ""
    data.spreads = pd.DataFrame(60.0, index=index, columns=prices.columns)               # what quotes in sixteenths cost
    then = behaviour.describe(weights, data)
    assert then["cost_per_year"] > 0.25 > today["cost_per_year"] and "trades far too much" in behaviour.problem([then], 10, 0.25)


def test_a_column_with_no_price_at_all_does_not_break_the_description():
    data, weights = _single_asset()
    data.prices["never"] = np.nan                                                    # a member whose window lies outside the sample
    data.models["never"] = CostModel()
    weights["never"] = 0.01
    report = behaviour.describe(weights, data)                                      # raised IndexError before
    assert report["cost_per_year"] == behaviour.describe(weights.drop(columns="never"), data)["cost_per_year"]


# ---- 4. the judge on members that come and go -----------------------------------------------------------------------
def _panel(arrivals: bool = True) -> pd.DataFrame:
    """2,000 days of 30 members and two columns with no price at all: the first 15 leave halfway and (with `arrivals`)
    15 others join then; one market factor drives them all."""
    rng = np.random.default_rng(42)
    index = pd.bdate_range("2010-01-01", periods=2000, tz="UTC")
    market = rng.normal(0.0005, 0.01, 2000)
    returns = market[:, None] + rng.normal(0.0, 0.004, (2000, 30))
    prices = pd.DataFrame(100.0 * np.cumprod(1.0 + returns, axis=0), index=index, columns=[f"x:M{k}" for k in range(30)])
    prices.iloc[1000:, :15] = np.nan
    if arrivals:
        prices.iloc[:1000, 15:] = np.nan
    prices["x:N0"] = prices["x:N1"] = np.nan
    return prices


def _trials(prices: pd.DataFrame) -> list[Trial]:
    free = CostModel(fee_bps=0.0, half_spread_bps=0.0, slippage_bps=0.0, impact_coeff=0.0)
    run = lambda name: vector.run_weights(prices, workflow.strategies.run(name, prices, {}), free, capital=1e6)   # noqa: E731
    return [Trial("buy_and_hold", {}, result=run("buy_and_hold")), Trial("equal_weight_members", {}, result=run("equal_weight_rebalanced"))]


def _hypothesis(prices: pd.DataFrame, title: str) -> dict:
    spec = {"instruments": list(prices.columns), "strategy": "made_up", "grid": {}, "interval": "1d", "start": "2010-01-01", "end": None}
    return {"source": "template", "family": "trend", "market_type": "equity", "title": title, "rationale": "", "spec": spec}


def _diluted_buy_and_hold(prices: pd.DataFrame):
    """Buy-and-hold as it was until 2026-12-10, built by hand: on each arrival the money is spread over every instrument
    that has EVER had a price, so the shares of the names that have left are parked in cash."""
    listed = prices.ffill().notna()
    arrivals = (listed & ~listed.shift(1, fill_value=False)).any(axis=1)
    weights = workflow.strategies._equal(prices.ffill()).where(arrivals, np.nan)
    return vector.run_weights(prices, weights, CostModel(fee_bps=0.0, half_spread_bps=0.0, slippage_bps=0.0, impact_coeff=0.0), capital=1e6)


def test_buy_and_hold_stays_invested_when_members_join_after_others_left_and_measures_a_market_rule_at_beta_one(lab):
    prices = _panel()
    trials = _trials(prices)
    gross = trials[0].result.weights.abs().sum(axis=1)
    assert gross.iloc[1500] == pytest.approx(1.0, abs=0.01) and gross.iloc[1001:].min() > 0.99    # invested in what still trades
    assert not workflow.basket_diluted(trials[0].result.weights)
    loaded = []
    out = workflow.judge_trials(lab.db, _hypothesis(prices, "holds the members"), trials, None,
                                lambda: loaded.append(1) or prices.pct_change(fill_method=None))
    m = out["metrics"]
    assert m["exposure_regressed_on"] == "basket" and m["beta_to_buy_and_hold"] == pytest.approx(1.0, abs=0.03) and loaded == []
    assert "buy_and_hold_diluted" not in m
    # the benchmark Sharpe and "did NOT beat buy-and-hold" are read against the invested book: about the members' own basket
    basket = workflow.tradable_basket(prices.pct_change(fill_method=None)).iloc[1:]
    oos = basket.iloc[m["first_train_periods"]:m["first_train_periods"] + m["oos_periods"]].fillna(0.0)
    assert m["benchmark_test_sharpe"] == pytest.approx(workflow.sharpe(oos, 252.0), abs=0.05)


def test_a_buy_and_hold_book_left_in_cash_is_replaced_by_the_basket_of_what_traded_each_day(lab):
    prices = _panel()
    rule = _trials(prices)[1]
    diluted = _diluted_buy_and_hold(prices)
    assert diluted.weights.iloc[1500].abs().sum() == pytest.approx(0.5, abs=0.05) and workflow.basket_diluted(diluted.weights)
    bench = Trial("buy_and_hold", {}, result=diluted)
    out = workflow.judge_trials(lab.db, _hypothesis(prices, "against a book in cash"), [bench, rule], None, lambda: prices.pct_change(fill_method=None))
    m = out["metrics"]
    assert m["exposure_regressed_on"] == "tradable_basket" and m["beta_to_buy_and_hold"] == pytest.approx(1.0, abs=0.03)
    assert "equal-weight basket of what could be traded on each bar" in m["buy_and_hold_diluted"]
    # without the safety net (no panel to build the basket from) the market rule's beta reads about 1.2 against that book
    bare = workflow.judge_trials(lab.db, _hypothesis(prices, "against a book in cash, no panel"), [bench, rule])["metrics"]
    assert bare["exposure_regressed_on"] == "basket" and bare["beta_to_buy_and_hold"] > 1.15 and "could not be loaded" in bare["buy_and_hold_diluted"]


def test_a_list_whose_members_only_leave_keeps_the_buy_and_hold_regression(lab):
    prices = _panel(arrivals=False)                                                  # like the 2015 S&P 500: nobody joins later
    trials = _trials(prices)
    assert not workflow.basket_diluted(trials[0].result.weights)
    loaded = []
    out = workflow.judge_trials(lab.db, _hypothesis(prices, "a fixed list"), trials, None, lambda: loaded.append(1) or prices.pct_change(fill_method=None))
    assert out["metrics"]["exposure_regressed_on"] == "basket" and "buy_and_hold_diluted" not in out["metrics"] and loaded == []


def test_the_tradable_basket_never_counts_a_missing_return_as_zero():
    returns = pd.DataFrame({"a": [0.01, np.nan, np.nan], "b": [0.03, 0.02, np.nan]})
    assert workflow.tradable_basket(returns).iloc[:2].tolist() == pytest.approx([0.02, 0.02]) and np.isnan(workflow.tradable_basket(returns).iloc[2])


def test_the_luck_bar_counts_25_years_out_of_sample_from_1996_and_the_same_companies_under_other_ids(lab, fake, tmp_path):
    u = workflow.available_universes(["crsp"])["crsp/sp500_pit"]
    first = workflow.needed_sharpe(lab.db, u)
    years = (pd.Timestamp.now(tz="UTC") - pd.Timestamp("1996-01-01", tz="UTC")).total_seconds() / (365.25 * 86400)
    edges, dev_end = workflow.sample_plan(int(years * 252.0), workflow.DEFAULT_THRESHOLDS, 252.0, True)
    assert first["out_of_sample_years"] == round((dev_end - edges[0]) / 252.0, 2) and first["out_of_sample_years"] > 24.5
    assert first["ideas_counted"] == 1 and first["luck_bar_sharpe"] == 0.0
    assert first["sharpe_needed"] == pytest.approx(1.645 / first["out_of_sample_years"] ** 0.5, rel=0.01)       # about 0.33
    assert workflow.needed_sharpe(lab.db, u, single_setting=False)["out_of_sample_years"] > 22.5

    folder = tmp_path / "data" / "crsp"
    folder.mkdir(parents=True)
    (folder / "aliases.json").write_text(json.dumps({_sym(LIVE[0]): "AAPL", _sym(DEAD[0]): "CELG"}), encoding="utf-8")
    for k, held in enumerate((["alpaca:AAPL@2015"], ["alpaca:CELG@2015", "alpaca:MSFT@2015"], ["alpaca:XOM@2015"])):
        hid, _ = lab.db.add_hypothesis(source="template", family="trend", market_type="equity", title=f"earlier {k}", rationale="r", spec={"instruments": held})
        lab.db.add_experiment(hid, engine="vector", fidelity="bars", strategy="ts_momentum", params={}, instruments=held, interval="1d",
                              start="2016-01-01", end="2026-11-01", status="ok")
    assert workflow.asset_key(LIVE[0]) == workflow.asset_key("alpaca:AAPL@2015") and workflow._prior_trials(lab.db, PIT) == 2
    later = workflow.needed_sharpe(lab.db, u)
    assert later["ideas_counted"] == 3 and later["luck_bar_sharpe"] > 0 and later["sharpe_needed"] > first["sharpe_needed"]


# ---- 5. what a hosted model is told ----------------------------------------------------------------------------------
def test_the_model_is_told_how_the_columns_behave_and_never_sees_an_id(lab, fake, monkeypatch):
    universes = workflow.available_universes(["crsp"])
    u = universes["crsp/sp500_pit"]
    brief = proposers.lab_brief({"crsp/sp500_pit": u}, lab.db)
    for words in ("members of the index on each date", "NaN before it joined and after it left", "over the columns that have a price on the current bar",
                  "About 20 columns have a price on any one day, out of the 30", "none of the per-instrument inputs", "fractions of a dollar to cents (2001)",
                  "pays heavily in the early years", "ids are licensed data and are not shown", "synthetic index members over time", "about, where given"):
        assert words in brief, words
    assert not IDS.search(brief) and _sym(LIVE[3]) not in brief
    assert proposers.shown_instruments(PIT[:3]).startswith("3 instruments (their ids are licensed data")      # not even a short list

    ok = proposers.check_proposal({"title": "t", "reason": "r", "universe": "crsp/sp500_pit", "instruments": "all"}, universes, set())
    assert ok["instruments"] == PIT
    with pytest.raises(ValueError) as wrong:
        proposers.check_proposal({"title": "t", "reason": "r", "universe": "crsp/sp500_pit", "instruments": ["crsp:99999"]}, universes, set())
    assert not IDS.search(str(wrong.value)) and "not shown" in str(wrong.value)
    hypothesis = proposers.to_hypothesis({**ok, "published_effect": None}, universes, "llm-code")
    assert "over the columns that have a price on the current bar" in hypothesis["spec"]["universe_notes"]
    code = proposers.coding_prompt(hypothesis, error=f"KeyError: '{LIVE[2]}'; close was 123.4567", previous=f'x = "{LIVE[4]}"', reply="block")
    assert not IDS.search(code) and "123.4567" not in code and "<number>" in code and "30 instruments (the columns of prices; their ids" in code
    assert "members of the index on each date" in code
    review = proposers.review_prompt(hypothesis, f'w = "{LIVE[5]}"', f"- target set on the bar of Mon: {LIVE[6]} from +0.00 to +0.05")
    assert not IDS.search(review) and "crsp:(licensed) from +0.00 to +0.05" in review

    hid, _ = lab.db.add_hypothesis(source="llm-code", family="generated", market_type="equity", title="lead lag among five members", rationale="r",
                                   spec={"instruments": PIT[:5], "universe": "crsp/sp500_pit", "strategy": "generated"})
    lab.db.add_verdict(hid, "inconclusive", f"positive walk-forward (Sharpe 0.40) but nothing is left (betas to each instrument {PIT[0]} 0.20)",
                       n_trials=1, details={"best_test_sharpe": 0.4})
    prompt = proposers.proposal_prompt(proposers.research_memory(lab.db), [{"title": "x", "verdict": "negative", "reason": f"held {PIT[1]}"}])
    assert not IDS.search(prompt) and "lead lag among five members" in prompt
    asked = []
    novelty.check(lab.db, "a different idea about members", "rank members by something else", PIT[:3], "1d", lambda system, p: asked.append(p) or {"novel": True})
    assert asked and not IDS.search(asked[0])
    sent = []
    monkeypatch.setattr(proposers.llm, "complete_json", lambda prompt, system=None, spec=None, **k: sent.append(prompt) or [])
    proposers.propose_spec(lab, universes, 1)
    assert sent and not IDS.search(sent[0]) and "1150 instruments (their ids are licensed" in sent[0]
    assert proposers.offered_universes(lab.db, universes, 1).keys() <= universes.keys()


def test_broad_published_effects_are_offered_there_and_those_needing_company_filings_are_not(lab, fake):
    wide = workflow.available_universes(["crsp"])["crsp/wide_pit"]
    assert wide["inputs"] == [] and wide["market_type"] == "equity"
    broad = [e for e in literature.EFFECTS if e["needs"].get("min_instruments", 0) >= 100 and not e["needs"].get("inputs")]
    filings = [e for e in literature.EFFECTS if set(e["needs"].get("inputs", ())) & {"earnings_day", "sec_fundamentals", "insider_transactions", "short_activity"}]
    assert len(broad) >= 8 and all(literature.fits(e, wide) for e in broad)
    assert filings and not any(literature.fits(e, wide) for e in filings)


def test_the_2015_stock_universe_is_described_exactly_as_before():
    from mqlab.adapters.alpaca import Alpaca
    u = Alpaca.research_universes["sp500_2015"]
    big = {"instruments": [f"alpaca:{s}" for s in u["symbols"]], "interval": "1d", "start": "2016-01-01", "end": "2026-11-01", "market_type": "equity",
           "has_funding": False, "note": u["note"], "inputs": ["earnings_day", "sec_fundamentals"]}
    assert proposers.universe_notes(big) == "" and '"about"' not in proposers.lab_brief({"alpaca/sp500_2015": big})
    assert proposers.shown_instruments(big["instruments"]).startswith("502 instruments, for example alpaca:")
    assert pipeline._not_forward_testable(["alpaca:CELG@2015", "alpaca:AAPL@2015"]) == ""
    assert "none of its 1 instruments" in pipeline._not_forward_testable(["alpaca:CELG@2015"])     # deliberate: nothing there can be filled
