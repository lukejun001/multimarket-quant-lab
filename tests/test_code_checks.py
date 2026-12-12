"""What stands between a model's code and the judge: the description of what the code does, the two reasons code is sent
back before any backtest, the author's own review of that description, and how the code is read out of an answer.
Offline."""
import textwrap

import numpy as np
import pandas as pd
import pytest

from mqlab import Lab, calendar_features as cal, settings
from mqlab.api import BacktestInputs
from mqlab.costs import CostModel
from mqlab.experiments import behaviour, generated, proposers

HYPOTHESIS = {"title": "Test idea", "rationale": "Hold for a month at a time.", "family": "generated", "market_type": "spot", "source": "llm-code",
              "spec": {"instruments": ["asset"], "interval": "1d", "start": None, "end": None, "strategy": "generated", "has_funding": False}}


def another(title):
    """A second idea: the ledger stores one hypothesis per distinct spec."""
    return {**HYPOTHESIS, "title": title, "spec": {**HYPOTHESIS["spec"], "proposal": title}}


@pytest.fixture
def inputs():
    index = pd.date_range("2020-01-01", periods=504, tz="UTC")
    prices = pd.DataFrame({"asset": 100 + np.arange(len(index)) / 10}, index=index)
    return BacktestInputs(prices, None, None, {"asset": CostModel(fee_bps=5.0, half_spread_bps=5.0)}, {"asset": 1.0}, 252, "1d")


@pytest.fixture
def lab(tmp_path, monkeypatch, inputs):
    monkeypatch.setattr(generated, "EXPERIMENTS_DIR", tmp_path)
    monkeypatch.setenv("MQLAB_RESEARCH_MAX_COST_PER_YEAR", "0.25")
    lab = Lab(str(tmp_path / "test.sqlite"))
    monkeypatch.setattr(lab, "backtest_inputs", lambda *_a, **_k: inputs)
    patterns = {"every bar": lambda n: np.where(np.arange(n) % 2 == 0, 1.0, -1.0), "monthly": lambda n: ((np.arange(n) // 21) % 2).astype(float),
                "weekly": lambda n: ((np.arange(n) // 5) % 2).astype(float)}
    monkeypatch.setattr(generated, "sandbox", lambda code, data, count: [{"params": {}, "weights": patterns[code](count)[:, None]}])
    yield lab
    lab.db.close()


def test_the_description_counts_trades_holding_turnover_and_cost_and_shows_no_result(inputs):
    weights = pd.DataFrame({"asset": ((np.arange(504) // 21) % 2).astype(float)}, index=inputs.prices.index)       # in for 21 bars, out for 21
    weights.iloc[30:40] = np.nan                                                                                     # NaN holds: no trade
    r = behaviour.describe(weights, inputs, {"k": 1})
    assert (r["trades"], r["bars"], r["years"], r["instruments_ever_held"]) == (23, 504, 2.0, 1)
    assert r["share_of_bars_in_a_position"] == 0.5 and r["average_holding_bars"] == pytest.approx(21.91, abs=0.01)
    assert r["turnover_per_year"] == 11.5 and r["cost_per_year"] == pytest.approx(11.5 * 0.001)                     # 10 bp a side on 11.5x turnover
    assert r["latest_trades"][-1] == {"target_set_on_bar": "Wed 2021-04-28", "traded_at_the_close_of_bar": "Thu 2021-04-29", "targets": {"asset": [0.0, 1.0]}}
    said = behaviour.text([r], 1, "1d")
    assert "23 trades" in said and "which costs 1." in said and "target set on the bar of Wed 2021-04-28, traded at the close of the bar of Thu 2021-04-29" in said
    assert not any(word in said.lower() for word in ("sharpe", "return", "drawdown", "earned", "won "))            # behaviour only


def test_on_session_bars_it_says_when_trades_are_executed_and_whether_nights_are_held():
    index = pd.DatetimeIndex([t for day in ("2025-09-15", "2025-09-16", "2025-09-17") for t in pd.date_range(day + " 13:00", periods=7, freq="1h", tz="UTC")])
    prices = pd.DataFrame({"SPY": np.linspace(100, 101, len(index))}, index=index)
    data = BacktestInputs(prices, None, None, {"SPY": CostModel()}, {"SPY": 1.0}, 252 * 7, "1h", features={"calendar": cal.calendar_frame(index, "1h", [])}, bars_per_day=7)
    late = pd.DataFrame({"SPY": np.tile([1, 1, 1, 1, 1, 1, 0.0], 3)}, index=index)       # goes flat on the LAST bar: too late, the sale is next morning
    right = pd.DataFrame({"SPY": np.tile([1, 1, 1, 1, 1, 0.0, 0.0], 3)}, index=index)    # flat set one bar before the last: sold at the close
    a, b = behaviour.describe(late, data), behaviour.describe(right, data)
    assert a["share_of_nights_holding_a_position"] == 1.0 and b["share_of_nights_holding_a_position"] == 0.0
    assert set(a["trades_executed_at_new_york_time"]) == {"10:00", "11:00"} and set(b["trades_executed_at_new_york_time"]) == {"11:00", "16:00"}
    assert "carries a position overnight on 100% of nights" in behaviour.text([a], 1, "1h") and "New York" in a["latest_trades"][0]["target_set_on_bar"]


def test_code_that_would_spend_too_much_on_trading_goes_back_before_any_backtest(lab):
    told = []
    out = generated.run_generated(lab, HYPOTHESIS, "every bar", lambda reason: told.append(reason) or "monthly")
    assert len(told) == 1 and "trades far too much" in told[0] and "turns over 504 times its equity a year" in told[0] and "costs 50% of equity a year" in told[0]
    assert "sharpe" not in told[0].lower() and "not a result" in told[0]
    rows = lab.db.experiments(out["hypothesis_id"])
    assert [(e["strategy"], e["status"]) for e in rows] == [("buy_and_hold", "ok"), ("generated", "rejected"), ("generated", "ok")]
    assert rows[1]["meta"]["stopped_before_backtest"] and rows[1]["n_trades"] == 0 and rows[1]["metrics_full"] == {}     # never backtested
    assert rows[2]["meta"]["behaviour"]["turnover_per_year"] == 11.5 and out["metrics"]["trials_this_hypothesis"] == 2  # counted as one trial, like any rejected attempt
    told.clear()
    stubborn = generated.run_generated(lab, another("Stubborn"), "every bar", lambda reason: told.append(reason) or "every bar")
    assert len(told) == 2 and stubborn["verdict"] in ("negative", "inconclusive")          # the last attempt is judged as it is, never dropped
    monkeypatch_off = pytest.MonkeyPatch()
    monkeypatch_off.setenv("MQLAB_RESEARCH_MAX_COST_PER_YEAR", "0")
    try:
        told.clear()
        generated.run_generated(lab, another("Unchecked"), "every bar", lambda reason: told.append(reason) or "monthly")
        assert told == []                                                                  # 0 switches the cost check off
    finally:
        monkeypatch_off.undo()


def test_the_author_is_shown_what_its_code_does_once_and_may_correct_it(lab):
    shown = []

    def review(code, description):
        shown.append((code, description))
        return "monthly" if code == "weekly" else None

    out = generated.run_generated(lab, HYPOTHESIS, "weekly", lambda reason: pytest.fail("no error to revise"), review=review)
    assert len(shown) == 1 and shown[0][0] == "weekly" and shown[0][1].startswith("WHAT THE CODE DOES on 504 1d bars")
    rows = lab.db.experiments(out["hypothesis_id"])
    assert [e["status"] for e in rows] == ["ok", "rejected", "ok"] and "did not match the hypothesis" in rows[1]["error"]
    assert rows[2]["meta"]["attempt"] == 2 and rows[2]["meta"]["behaviour"]["turnover_per_year"] == 11.5         # the corrected file is what was judged
    shown.clear()
    same = generated.run_generated(lab, another("Fine as written"), "monthly", lambda reason: pytest.fail("no error"), review=review)
    assert len(shown) == 1 and [e["status"] for e in lab.db.experiments(same["hypothesis_id"])] == ["ok", "ok"]   # MATCHES: straight to the judge

    def broken(code, description):
        raise RuntimeError("the model did not answer")
    kept = generated.run_generated(lab, another("Review failed"), "monthly", lambda reason: pytest.fail("no error"), review=broken)
    assert [e["status"] for e in lab.db.experiments(kept["hypothesis_id"])] == ["ok", "ok"]                       # a failed review drops nothing


def test_code_is_read_from_a_fenced_block_a_json_object_or_a_bare_file():
    file = "import numpy as np\nPARAM_GRID = {}\ndef signal(prices, volumes, funding, params, features):\n    return prices * 0\n"
    assert proposers.extract_code("Here it is:\n```python\n" + file + "```\nDone.") == file
    assert proposers.extract_code("```\n" + file + "```") == file and proposers.extract_code({"code": file}) == file
    assert proposers.extract_code('{"code": "def signal(p, v, f, q, x):\\n    return p * 0"}').startswith("def signal") and proposers.extract_code(file) == file
    two = "```python\nprint('a helper')\n```\nand\n```python\n" + file + "```"
    assert proposers.extract_code(two) == file                                             # the block that holds the signal
    for bad in ("```python\n" + file, "I could not do it.", {"code": ""}, 7, "```python\nx = 1\n```"):
        with pytest.raises(ValueError, match="one ```python code block"):
            proposers.extract_code(bad)                                                    # an unclosed fence is a cut-off answer
    prompt = proposers.coding_prompt(HYPOTHESIS, reply="block")
    assert "ONE ```python code block" in prompt and '{"code"' not in prompt and '{"code"' in proposers.coding_prompt(HYPOTHESIS)
    review = proposers.review_prompt(HYPOTHESIS, file, "WHAT THE CODE DOES ...")
    assert "MATCHES" in review and "DIFFERS:" in review and "you have been shown none" in review and "Hold for a month at a time." in review


def test_the_example_shown_to_models_is_a_correct_signal():
    namespace = {}
    exec(textwrap.dedent(proposers.EXAMPLE_SIGNAL), namespace)
    index = pd.date_range("2020-01-01", periods=600, freq="B", tz="UTC")
    rng = np.random.default_rng(0)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (600, 3)), axis=0)), index=index, columns=list("abc"))
    full = namespace["signal"](prices, None, None, {"lookback": 60}, None)
    cut = namespace["signal"](prices.iloc[:400], None, None, {"lookback": 60}, None)
    assert np.allclose(full.iloc[:400].to_numpy(), cut.to_numpy(), equal_nan=True)         # nothing changes when history is cut: no look-ahead
    decided = full.dropna(how="all")
    assert 20 <= len(decided) <= 28 and (decided.sum(axis=1) == 1.0).all() and proposers.EXAMPLE_SIGNAL in proposers.CONTRACT
    assert "traded at the close of bar t+1" in proposers.CONTRACT and "NaN holds the position" in proposers.CONTRACT


def test_each_proposal_is_offered_a_few_universes_leaning_to_the_least_researched(tmp_path):
    lab = Lab(str(tmp_path / "u.sqlite"))
    universes = {f"x/u{i}": {"instruments": [f"x:{i}"], "interval": "1d", "market_type": "etf"} for i in range(8)}
    assert proposers.offered_universes(lab.db, universes, 0) is universes and proposers.offered_universes(lab.db, universes, 8) is universes
    for n in range(60):                                                                    # one universe has been worked to death
        lab.db.add_hypothesis(source="llm-code", family="generated", market_type="etf", title=f"t{n}", rationale="r", spec={"universe": "x/u0", "n": n})
    draws = []
    for n in range(40):
        offer = proposers.offered_universes(lab.db, universes, 3)
        assert len(offer) == 3 and set(offer) <= set(universes) and offer == proposers.offered_universes(lab.db, universes, 3)    # same ledger, same offer
        draws.extend(offer)
        lab.db.add_hypothesis(source="llm-code", family="generated", market_type="etf", title=f"more{n}", rationale="r", spec={"universe": None, "n": 100 + n})
    assert draws.count("x/u0") < 6 and min(draws.count(f"x/u{i}") for i in range(1, 8)) > 6    # 3 of 8 would be 15 each by chance
    lab.db.close()


def test_trials_are_counted_by_asset_whichever_source_served_it(tmp_path):
    from mqlab.experiments.workflow import _prior_trials, asset_key
    assert asset_key("yahoo:SPY") == asset_key("alpaca:SPY") == asset_key("tiingo:SPY") == "ticker:SPY"
    assert asset_key("yahoo:JPY=X") == asset_key("dukascopy:USDJPY") == "fx:USDJPY" and asset_key("yahoo:EURUSD=X") == "fx:EURUSD"
    coin = {asset_key(i) for i in ("binance_spot:BTCUSDT", "hyperliquid:BTC", "okx:BTC-USDT", "okx:BTC-USDT-SWAP", "deribit:BTC-PERPETUAL",
                                   "coinbase_perp:BIP", "yahoo:BTC-USD")}
    assert coin == {"crypto:BTC"} and asset_key("binance_spot:ETHUSDT") == "crypto:ETH"
    assert asset_key("yahoo:ES=F") == "ticker:SPY" and asset_key("yahoo:NQ=F") == asset_key("alpaca:QQQ") and asset_key("yahoo:GC=F") == asset_key("yahoo:GLD")
    for own in ("deribit:BTC-27DEC26-100000-C", "yahoo:ZN=F", "osrs_ge:2", "eve_online:10000002:34", "tiingo:IBM"):     # nothing else is the same thing
        assert asset_key(own) not in {"ticker:SPY", "crypto:BTC"} and asset_key(own) == asset_key(own)
    assert asset_key("osrs_ge:2") == "osrs_ge:2"

    lab = Lab(str(tmp_path / "a.sqlite"))

    def idea(n, instruments, runs=1, strategy="ts_momentum", status="ok"):
        hid, _ = lab.db.add_hypothesis(source="template", family="trend", market_type="etf", title=f"t{n}", rationale="r", spec={"n": n})
        for _ in range(runs):
            lab.db.add_experiment(hid, engine="vector", fidelity="bars", strategy=strategy, params={}, instruments=instruments, interval="1d",
                                  start=None, end=None, status=status, metrics_full={"sharpe_per_period": 0.01} if status == "ok" else None)
    idea(1, ["yahoo:SPY", "yahoo:TLT"], runs=5)            # a grid of five is one idea
    idea(2, ["alpaca:SPY"], runs=3)
    idea(3, ["alpaca:SPY"], status="rejected")              # never backtested: nobody saw a result
    idea(4, ["yahoo:SPY"], strategy="buy_and_hold")         # the benchmark is not an idea
    idea(5, ["yahoo:QQQ"])
    assert _prior_trials(lab.db, ["tiingo:SPY"]) == 2               # the first idea on Tiingo's SPY is the third on SPY
    assert _prior_trials(lab.db, ["tiingo:IBM"]) == 0 and _prior_trials(lab.db, ["tiingo:TLT"]) == 1
    lab.db.close()


def test_a_closed_venue_can_be_a_whole_adapter_or_a_pattern_of_instruments(monkeypatch):
    monkeypatch.setenv("MQLAB_ACCESS_CLOSED_VENUES", "deribit,okx:*-SWAP")
    assert settings.closed_to_owner(["okx:BTC-USDT", "yahoo:SPY"]) == [] and settings.closed_to_owner(["okx:BTC-USDT", "okx:BTC-USDT-SWAP"]) == ["okx:*-SWAP"]
    assert settings.closed_to_owner(["deribit:BTC-PERPETUAL", "okx:ETH-USDT-SWAP"]) == ["deribit", "okx:*-SWAP"]


def test_a_busy_model_is_asked_again_and_a_refusal_is_not(monkeypatch):
    from mqlab import llm
    waits, calls = [], []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    script = iter([llm.LLMError("nvidia answered HTTP 503: Overloaded"), llm.LLMError("x answered HTTP 502"), "fine"])

    def busy(model, prompt, system, timeout):
        calls.append(model)
        step = next(script)
        if isinstance(step, Exception):
            raise step
        return step
    monkeypatch.setitem(llm.PROVIDERS, "busy", busy)
    assert llm.complete("hi", spec="busy:m") == "fine" and waits == list(llm.RETRY_AFTER_S) and len(calls) == 3

    def refuses(model, prompt, system, timeout):
        calls.append("refused")
        raise llm.LLMError("Your balance is empty")
    monkeypatch.setitem(llm.PROVIDERS, "broke", refuses)
    with pytest.raises(llm.LLMError, match="balance is empty"):
        llm.complete("hi", spec="broke:m")
    assert calls.count("refused") == 1 and len(waits) == 2                                 # not retried: waiting does not refill an allowance


def test_a_model_that_goes_away_before_writing_code_costs_no_idea(tmp_path, monkeypatch):
    """Idea 149 was proposed, then the free model refused every coding call; the idea was stored as an error and its
    published effect charged with a failed attempt. Now nothing is recorded and the session ends."""
    from mqlab import llm
    from mqlab.experiments import literature
    universes = {"alpaca/sector_etfs_1h": {"instruments": [f"x:{c}" for c in "ABCDEF"], "interval": "1h", "start": "2020-01-01", "end": "2021-01-01",
                                           "market_type": "etf", "has_funding": False}}
    lab = Lab(db_path=str(tmp_path / "e.sqlite"))
    replies = iter(['{"title": "Residual reversal", "reason": "the residual reverts", "universe": "alpaca/sector_etfs_1h", "instruments": ["x:A", "x:B"], '
                    '"published_effect": "residual_reversal_statistical_arbitrage"}'])           # an empty ledger: nothing to compare it with

    def scripted(model, prompt, system, timeout):
        try:
            return next(replies)
        except StopIteration:
            raise llm.LLMError("opencode returned no text: Your balance is empty") from None
    monkeypatch.setitem(llm.PROVIDERS, "scripted", scripted)
    monkeypatch.setattr("mqlab.experiments.generated.run_generated", lambda *a, **k: pytest.fail("nothing to run"))
    results, notes = proposers.propose_code(lab, universes, n=3, llm_spec="scripted:m")
    assert results == [] and len(notes) == 1 and "stopped answering before it wrote any code" in notes[0] and "was not recorded" in notes[0]
    assert lab.db.hypotheses() == []                                                       # and the two remaining rounds were not attempted
    # an idea already stored that way (149) does not count against its effect either
    hid, _ = lab.db.add_hypothesis(source="llm-code", family="generated", market_type="etf", title="Old outage", rationale="r",
                                   spec={"published_effect": "residual_reversal_statistical_arbitrage", "instruments": ["x:A"]})
    lab.db.add_experiment(hid, engine="vector", fidelity="bars", strategy="generated", params={}, instruments=["x:A"], interval="1h", start=None, end=None,
                          status="error", error="LLMError: opencode returned no text", meta={"attempt": 1})
    lab.db.add_verdict(hid, "error", "every run failed: opencode returned no text")
    assert literature.attempts(lab.db)["residual_reversal_statistical_arbitrage"] == {"tested": [], "unjudged": []}
    lab.db.add_experiment(hid, engine="vector", fidelity="bars", strategy="generated", params={}, instruments=["x:A"], interval="1h", start=None, end=None,
                          status="rejected", error="look-ahead", meta={"attempt": 2, "code_path": "experiments/generated/abc.py"})
    assert literature.attempts(lab.db)["residual_reversal_statistical_arbitrage"]["unjudged"] == [hid]     # code was written and failed: that is an attempt
    lab.db.close()
