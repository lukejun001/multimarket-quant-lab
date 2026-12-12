"""Replicating ideas on a universe they never saw (offline, synthetic data): a backtest-only source like CRSP, served
by a fake adapter registered for the test. Universe-resolved replication, the default independent window, refusals
that record nothing, forward tests refused on a source with no live quotes, the CRSP alias in the trial count, the
research loop left untouched, licensed identifiers kept out of the published ledger, and the command line."""
from __future__ import annotations

import json
import os
import re
import sys
import types

import numpy as np
import pandas as pd
import pytest

from mqlab import Lab, adapters, cli, pipeline
from mqlab.adapters import base
from mqlab.api import BacktestInputs
from mqlab.calendar_features import calendar_frame
from mqlab.costs import CostModel
from mqlab.experiments import db as ledger_db, generated, workflow
from mqlab.experiments.signal_contract import parameter_sets, validate_weights
from mqlab.types import DataKind, Instrument, MarketType

CRSP = [f"crsp:{10000 + 7 * k}" for k in range(30)]                       # 30 permnos: a universe of another size
WIDE = [f"fakealp:S{k}@2015" for k in range(12)]                           # the universe the ideas were written for
LUCK = "positive walk-forward (Sharpe 2.00) but deflated Sharpe 0.10 is below 0.95 after 7 ideas on the same assets (not distinguishable from luck)"

#: Generic: once a month, long the three best and short the three worst of whatever columns it is handed.
GENERIC = '''import numpy as np
import pandas as pd

PARAM_GRID = {"lookback": [20]}

def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    past = prices.pct_change(params["lookback"])
    months = prices.index.month.to_numpy()
    for t in np.flatnonzero(np.r_[False, months[1:] != months[:-1]]):
        row = past.iloc[t]
        if row.notna().sum() >= 6:
            ranked = row.dropna().sort_values()
            out.iloc[t] = 0.0
            out.loc[out.index[t], ranked.index[-3:]] = 1.0 / 6
            out.loc[out.index[t], ranked.index[:3]] = -1.0 / 6
    return out
'''
NEVER_TRADES = GENERIC.replace("if row.notna().sum() >= 6:", "if False:")
NEEDS_EARNINGS = GENERIC.replace("past = prices.pct_change", 'flags = features.get("earnings_day")\n    past = prices.pct_change')
NEEDS_FOMC = GENERIC.replace("past = prices.pct_change", 'fed = features["calendar"]["fomc_day"]\n    past = prices.pct_change')
USES_VIX = GENERIC.replace("past = prices.pct_change", 'vix = features["context"]["vix"]\n    past = prices.pct_change')
POSITIONAL = GENERIC.replace("past = prices.pct_change(params[\"lookback\"])", "past = prices.pct_change(params[\"lookback\"])\n    lead = prices.iloc[:, 0]")
NAMES_ONE = GENERIC.replace("past = prices.pct_change", 'anchor = prices["fakealp:S0@2015"]\n    past = prices.pct_change')


class _FakeCrsp(base.MarketAdapter):
    """History only, like the CRSP adapter: no research universes, one replication universe, no live quotes."""
    id = "crsp"
    name = "fake CRSP for tests"
    market_types = (MarketType.EQUITY,)
    kinds = (DataKind.BARS,)
    intervals = ("1d",)
    backtest_only = True
    research_universes: dict = {}
    replication_universes = {
        "sp500_1995": {"instruments": CRSP, "interval": "1d", "start": "2006-01-01", "end": "2026-01-01", "description": "synthetic"},
        "recent": {"instruments": CRSP, "interval": "1d", "start": "2014-01-01", "end": "2026-01-01", "description": "too little before 2016"},
    }

    def quotable(self, symbol):
        return False

    def list_instruments(self, **_):
        return [self.instrument(i.split(":", 1)[1]) for i in CRSP]

    def instrument(self, symbol):
        return Instrument(adapter=self.id, symbol=symbol, market_type=MarketType.EQUITY)

    def fetch(self, symbol, kind, start, end, interval):
        raise AssertionError("the tests never fetch")

    def cost_model(self, instrument):
        return CostModel()


class _FakeAlpaca(_FakeCrsp):
    """A live source whose research universe the ideas were written for."""
    id = "fakealp"
    backtest_only = False
    research_universes = {"wide": {"symbols": [i.split(":", 1)[1] for i in WIDE], "interval": "1d", "start": "2016-01-01", "end": "2026-11-01"}}
    replication_universes: dict = {}

    def quotable(self, symbol):
        return True


@pytest.fixture
def venues(monkeypatch):
    adapters.load_all()
    for cls in (_FakeCrsp, _FakeAlpaca):
        monkeypatch.setitem(base._ADAPTERS, cls.id, cls)
        monkeypatch.setitem(base._INSTANCES, cls.id, cls())
    return base._INSTANCES


@pytest.fixture
def lab(tmp_path, monkeypatch, venues):
    monkeypatch.setenv("MQLAB_PAPER_DIR", str(tmp_path / "paper"))
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr("mqlab.paths.GENERATED_DIR", tmp_path)          # these tests archive their signal code in their own folder
    lab = Lab(db_path=str(tmp_path / "experiments.sqlite"))
    lab.calls = []
    lab.extra = {}                                           # per-instrument inputs the fake data carries

    def backtest_inputs(instruments, start, end, interval, liquidity=True, costs=None, *, needs_funding=False, refresh=False, features=False):
        lab.calls.append((list(instruments), start, end))
        index = pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end) - pd.Timedelta(days=1), tz="UTC")
        rng = np.random.default_rng(len(instruments))
        prices = pd.DataFrame(100.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.01, (len(index), len(instruments))), axis=0), index=index, columns=list(instruments))
        extra = None
        if features:
            extra = {"calendar": calendar_frame(index, "1d", []), "context": pd.DataFrame({"vix": 20.0}, index=index)}
            extra.update({k: pd.DataFrame(1.0, index=index, columns=list(instruments)) for k in lab.extra.get("keys", [])})
        return BacktestInputs(prices, None, None, {i: CostModel() for i in instruments}, {i: 1.0 for i in instruments}, 252.0, "1d", extra)
    monkeypatch.setattr(lab, "backtest_inputs", backtest_inputs)

    def local_sandbox(source, data, count):                 # the sandbox's job, in this process: the code is the test's own
        data = data.head(count)
        space: dict = {}
        exec(compile(source, "signal.py", "exec"), space)
        trials = []
        for params in parameter_sets(space.get("PARAM_GRID", {})):
            try:
                weights = space["signal"](data.prices, data.volumes, data.funding, params, generated.sent_features(source, data.features))
                trials.append({"params": params, "weights": validate_weights(weights, data.prices)})
            except Exception as exc:
                trials.append({"params": params, "error": f"{type(exc).__name__}: {exc}"})
        return trials
    monkeypatch.setattr(generated, "sandbox", local_sandbox)
    yield lab
    lab.db.close()


def _generated_idea(lab, tmp_path, code, title="cross-sectional rule", instruments=WIDE, universe="fakealp/wide", verdict="inconclusive"):
    path = tmp_path / f"{abs(hash(code))}.py"
    path.write_text(code, encoding="utf-8")
    spec = {"strategy": "generated", "instruments": list(instruments), "interval": "1d", "start": "2016-01-01", "end": "2026-11-01", "has_funding": False,
            "proposal": title, **({"universe": universe} if universe else {})}
    hid, _ = lab.db.add_hypothesis(source="llm-code", family="generated", market_type="equity", title=title, rationale="r", spec=spec)
    eid = lab.db.add_experiment(hid, engine="vector", fidelity="bars", strategy="generated", params={"lookback": 20}, instruments=list(instruments), interval="1d",
                                start="2016-01-01", end="2026-11-01", status="ok", meta={"code_path": str(path), "code_sha256": "x", "gross_target_limit": 1.0})
    lab.db.add_verdict(hid, verdict, LUCK, best_experiment_id=eid, n_trials=7, details={"best_test_sharpe": 2.0})
    return hid


def _replications(lab):
    return sum(1 for e in lab.db.experiments() if e["meta"].get("replication"))


# ---- replication on another universe -------------------------------------------------------------------------------
def test_a_generic_idea_replicates_on_a_universe_of_another_size_on_dates_it_never_saw(lab, tmp_path):
    hid = _generated_idea(lab, tmp_path, GENERIC)
    out = pipeline.replicate(lab, hid, universe="crsp/sp500_1995")
    assert out["recorded"] and out["universe"] == "crsp/sp500_1995" and out["n_instruments"] == 30
    assert lab.calls[-1] == (CRSP, "2006-01-01", "2016-01-01")                 # the default window ends where the idea's sample began
    assert out["independent_dates"] is True and out["dates"] == "independent" and out["end"] < "2016-01-01"
    assert out["window"].startswith("default: the part of crsp/sp500_1995 before the sample")
    assert "fixed half-spread" in out["spreads"] and out["trades"] > 0
    assert "on crsp/sp500_1995 (30 instruments" in out["reason"]
    saved = lab.db.experiments(hid)[-1]
    assert saved["meta"]["replication"] is True and saved["meta"]["universe"] == "crsp/sp500_1995" and saved["instruments"] == CRSP
    assert (saved["start"], saved["end"]) == ("2006-01-01", "2016-01-01")
    details = lab.db.latest_verdict(hid)["details"]["replication"]
    assert details["universe"] == "crsp/sp500_1995" and details["n_instruments"] == 30 and details["independent_dates"] is True
    assert _replications(lab) == 1

    text = lab.db.export_jsonl(tmp_path / "ledger.jsonl").read_text(encoding="utf-8")       # the published ledger names no permno
    assert not re.search(r"crsp:\d+", text) and "crsp:(30 instruments, licensed)" in text


def test_costs_from_per_date_spreads_are_named_when_the_data_carries_them(lab, tmp_path, monkeypatch):
    plain = lab.backtest_inputs

    def with_spreads(*a, **k):
        data = plain(*a, **k)
        data.spreads = data.prices * 0.0
        return data
    monkeypatch.setattr(lab, "backtest_inputs", with_spreads)
    out = pipeline.replicate(lab, _generated_idea(lab, tmp_path, GENERIC), universe="crsp/sp500_1995")
    assert out["spreads"] == "per-date spreads carried by the data" and "per-date spreads" in out["reason"]


def test_explicit_dates_on_a_universe_overlapping_the_sample_are_supporting_only(lab, tmp_path):
    hid = _generated_idea(lab, tmp_path, GENERIC)
    out = pipeline.replicate(lab, hid, "2017-01-01", "2020-01-01", universe="crsp/sp500_1995")
    assert out["recorded"] and out["independent_dates"] is False and out["window"] == "given" and lab.calls[-1][1:] == ("2017-01-01", "2020-01-01")
    assert out["dates"] == "overlapping the original sample: supporting only"
    assert out["verdict"] == "negative" if (out["sharpe"] or 0.0) <= 0 else ("supporting only" in out["reason"] and out["verdict"] == out["verdict_before"])


def test_no_three_year_stretch_outside_the_sample_is_refused_and_nothing_is_recorded(lab, tmp_path):
    hid = _generated_idea(lab, tmp_path, GENERIC)
    before = (len(lab.db.experiments()), len(lab.db.verdicts()))
    with pytest.raises(ValueError, match="no stretch of at least 3 years of crsp/recent"):
        pipeline.replicate(lab, hid, universe="crsp/recent")
    assert (len(lab.db.experiments()), len(lab.db.verdicts())) == before and lab.calls == []


def test_a_rule_with_positional_legs_or_chosen_instruments_keeps_the_strict_count(lab, tmp_path):
    hid, _ = lab.db.add_hypothesis(source="template", family="trend", market_type="equity", title="momentum on one stock", rationale="r",
                                   spec={"instruments": [WIDE[0]], "strategy": "ts_momentum", "grid": {"lookback": [5]}, "interval": "1d",
                                         "start": "2016-01-01", "end": "2026-11-01"})
    eid = lab.db.add_experiment(hid, engine="vector", fidelity="bars", strategy="ts_momentum", params={"lookback": 5}, instruments=[WIDE[0]], interval="1d",
                                start="2016-01-01", end="2026-11-01", status="ok", meta={})
    lab.db.add_verdict(hid, "inconclusive", LUCK, best_experiment_id=eid, n_trials=3)
    with pytest.raises(ValueError, match="needs 1 instruments, like the original.*built-in strategy, whose instruments are positional legs"):
        pipeline.replicate(lab, hid, universe="crsp/sp500_1995")
    chosen = _generated_idea(lab, tmp_path, GENERIC, "five chosen names", instruments=WIDE[:5])
    with pytest.raises(ValueError, match="used 5 chosen instruments of fakealp/wide, not all 12"):
        pipeline.replicate(lab, chosen, universe="crsp/sp500_1995")
    hand_picked = _generated_idea(lab, tmp_path, GENERIC, "no universe", universe=None)
    with pytest.raises(ValueError, match="hand-picked list of instruments"):
        pipeline.replicate(lab, hand_picked, universe="crsp/sp500_1995")
    for code, why in ((POSITIONAL, "a column by fixed position"), (NAMES_ONE, "'fakealp:S0@2015'")):
        with pytest.raises(ValueError, match=f"addresses particular instruments: {why}"):
            pipeline.replicate(lab, _generated_idea(lab, tmp_path, code, f"addresses {why}"), universe="crsp/sp500_1995")
    assert _replications(lab) == 0


def test_an_idea_needing_an_input_the_universe_lacks_cannot_be_replicated_and_is_not_counted(lab, tmp_path):
    for code, needed in ((NEEDS_EARNINGS, "earnings_day"), (NEEDS_FOMC, "fomc_day")):
        hid = _generated_idea(lab, tmp_path, code, f"needs {needed}")
        verdicts = len(lab.db.verdicts())
        out = pipeline.replicate(lab, hid, universe="crsp/sp500_1995")
        assert out["status"] == "cannot_replicate" and out["recorded"] is False and out["replicated"] is None
        assert out["reason"].startswith(f"cannot be replicated here: needs {needed}") and "crsp/sp500_1995" in out["reason"]
        assert lab.db.latest_verdict(hid)["reason"] == LUCK and len(lab.db.verdicts()) == verdicts
    assert _replications(lab) == 0
    later = pipeline.replicate(lab, _generated_idea(lab, tmp_path, GENERIC, "a later one"), universe="crsp/sp500_1995")
    assert later["replications_run_before_this_one"] == 0 and later["needed_t_stat"] == pytest.approx(pipeline.replication_needed_t(0))

    lab.extra["keys"] = ["earnings_day"]                                        # where the input exists, the same idea runs
    assert pipeline.replicate(lab, _generated_idea(lab, tmp_path, NEEDS_EARNINGS, "has it"), universe="crsp/sp500_1995")["recorded"]
    assert pipeline.replicate(lab, _generated_idea(lab, tmp_path, USES_VIX, "context it has"), universe="crsp/sp500_1995")["recorded"]


def test_a_rule_that_never_trades_there_is_not_testable_and_not_counted(lab, tmp_path):
    hid = _generated_idea(lab, tmp_path, NEVER_TRADES)
    out = pipeline.replicate(lab, hid, universe="crsp/sp500_1995")
    assert out["status"] == "not_testable" and out["recorded"] is False and out["reason"].startswith("not testable here: the frozen rule never traded")
    assert _replications(lab) == 0 and lab.db.latest_verdict(hid)["reason"] == LUCK


def test_unknown_universes_and_mixed_arguments_are_clear_errors(lab, tmp_path):
    hid = _generated_idea(lab, tmp_path, GENERIC)
    with pytest.raises(ValueError, match="unknown universe 'crsp/nope': crsp offers recent, sp500_1995"):
        pipeline.replicate(lab, hid, universe="crsp/nope")
    with pytest.raises(ValueError, match="there is no adapter 'nosuch'"):
        pipeline.replicate(lab, hid, universe="nosuch/x")
    with pytest.raises(ValueError, match="looks like '<adapter>/<name>'"):
        pipeline.replicate(lab, hid, universe="sp500_1995")
    with pytest.raises(ValueError, match="not both"):
        pipeline.replicate(lab, hid, instruments=CRSP, universe="crsp/sp500_1995")
    assert pipeline.replication_universe("fakealp/wide")["instruments"] == WIDE           # research universes resolve too
    assert _replications(lab) == 0


# ---- no forward test without live quotes -----------------------------------------------------------------------------
def _crsp_idea(lab, verdict="promising"):
    hid, _ = lab.db.add_hypothesis(source="pilot", family="generated", market_type="equity", title=f"judged on CRSP {verdict}", rationale="r",
                                   spec={"instruments": CRSP, "strategy": "generated", "interval": "1d", "start": "2006-01-01", "end": "2016-01-01"})
    eid = lab.db.add_experiment(hid, engine="vector", fidelity="bars", strategy="generated", params={}, instruments=CRSP, interval="1d",
                                start="2006-01-01", end="2016-01-01", status="ok", meta={"code_path": "x.py", "code_sha256": "x"})
    lab.db.add_verdict(hid, verdict, "walk-forward Sharpe 1.50", best_experiment_id=eid, n_trials=2)
    return hid


def test_promote_refuses_instruments_with_no_live_quotes_by_id_and_skips_them_in_bulk(lab):
    hid = _crsp_idea(lab)
    with pytest.raises(ValueError, match=f"idea {hid} cannot be forward-tested: its instruments come from crsp, which serves history only"):
        pipeline.promote(lab, [hid])
    out = pipeline.promote(lab)
    assert out["promoted"] == [] and out["skipped"] == [{"hypothesis_id": hid, "reason": "cannot be forward-tested: its instruments come from crsp, "
                                                                                        "which serves history only (no live quotes)"}]
    assert lab.db.deployments(status=None) == []


def test_a_forward_step_never_runs_on_a_source_with_no_live_quotes(lab):
    hid = _crsp_idea(lab)
    lab.db.add_deployment(hid, account="idea-crsp-1", capital=100_000.0, config={"kind": "generated", "instruments": CRSP, "interval": "1d", "start": "2006-01-01",
                                                                                  "needs_funding": False, "strategy": "generated", "params": {}}, baseline={})
    step, = pipeline.paper(lab)["steps"]
    assert step["acted"] is False and "crsp serves history only" in step["reason"] and lab.calls == []


# ---- the trial count and the research loop ---------------------------------------------------------------------------
def test_a_crsp_permno_is_the_ticker_its_alias_file_names(tmp_path, monkeypatch):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(workflow, "_CRSP_RECHECK_S", 0.0)
    assert workflow.asset_key("crsp:90101") == "crsp:90101"                       # no file: no aliases, no error
    folder = tmp_path / "data" / "crsp"
    folder.mkdir(parents=True)
    aliases = folder / "aliases.json"
    aliases.write_text(json.dumps({"90101": "AAPL", "90102": "MSFT"}), encoding="utf-8")
    assert workflow.asset_key("crsp:90101") == "ticker:AAPL" == workflow.asset_key("alpaca:AAPL@2015")
    assert workflow.asset_key("crsp:99999") == "crsp:99999"
    aliases.write_text(json.dumps({"90101": "GOOGL"}), encoding="utf-8")
    os.utime(aliases, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))         # a new modification time, whatever the clock's resolution
    assert workflow.asset_key("crsp:90101") == "ticker:GOOGL" and workflow.asset_key("crsp:90102") == "crsp:90102"
    aliases.write_text("{not json", encoding="utf-8")
    assert workflow.asset_key("crsp:90101") == "crsp:90101"
    aliases.unlink()
    assert workflow.asset_key("crsp:90101") == "crsp:90101"

    aliases.write_text(json.dumps({"90101": "AAPL"}), encoding="utf-8")         # the judge counts an Alpaca idea on the same company
    db = ledger_db.ExperimentDB(tmp_path / "trials.sqlite")
    hid, _ = db.add_hypothesis(source="template", family="trend", market_type="equity", title="on Apple", rationale="r", spec={"instruments": ["alpaca:AAPL@2015"]})
    db.add_experiment(hid, engine="vector", fidelity="bars", strategy="ts_momentum", params={}, instruments=["alpaca:AAPL@2015"], interval="1d",
                      start="2016-01-01", end="2026-11-01", status="ok")
    assert workflow._prior_trials(db, ["crsp:90101"]) == 1 and workflow._prior_trials(db, ["crsp:90102"]) == 0
    db.close()


def test_needed_sharpe_honours_a_universe_that_ended_in_the_past(lab):
    ended = workflow.needed_sharpe(lab.db, {"instruments": CRSP, "interval": "1d", "start": "1996-01-01", "end": "2016-01-01"})
    same_length = workflow.needed_sharpe(lab.db, {"instruments": CRSP, "interval": "1d", "start": "2006-01-01", "end": "2026-01-01"})
    open_ended = workflow.needed_sharpe(lab.db, {"instruments": CRSP, "interval": "1d", "start": "1996-01-01", "end": None})
    edges, dev_end = workflow.sample_plan(int(20.0 * 252), workflow.DEFAULT_THRESHOLDS, 252.0, True)
    assert ended["out_of_sample_years"] == same_length["out_of_sample_years"] == pytest.approx((dev_end - edges[0]) / 252.0, abs=0.02)
    assert open_ended["out_of_sample_years"] > ended["out_of_sample_years"] + 5


def test_scheduled_research_is_unchanged_by_a_backtest_only_source(tmp_path, monkeypatch):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MQLAB_RESEARCH_HORIZON", "any")
    monkeypatch.setenv("MQLAB_RESEARCH_TESTABLE_ONLY", "false")
    adapters.load_all()
    monkeypatch.delitem(base._ADAPTERS, "crsp", raising=False)
    monkeypatch.delitem(base._INSTANCES, "crsp", raising=False)
    lab = Lab(db_path=str(tmp_path / "experiments.sqlite"))
    without = (sorted(workflow.available_universes()), sorted(pipeline.research_universes(lab)[0]))

    class Researchable(_FakeCrsp):                                              # even one that listed research universes is left out
        research_universes = {"sp500_1995": {"symbols": [i.split(":", 1)[1] for i in CRSP], "interval": "1d", "start": "2006-01-01", "end": "2026-01-01"}}
    for cls in (_FakeCrsp, Researchable):
        monkeypatch.setitem(base._ADAPTERS, "crsp", cls)
        monkeypatch.setitem(base._INSTANCES, "crsp", cls())
        assert (sorted(workflow.available_universes()), sorted(pipeline.research_universes(lab)[0])) == without
        assert not any(k.startswith("crsp/") for k in workflow.available_universes())
    lab.db.close()


# ---- the published ledger ----------------------------------------------------------------------------------------------
def test_the_exported_ledger_names_no_licensed_identifier(tmp_path):
    db = ledger_db.ExperimentDB(tmp_path / "ledger.sqlite")
    few = CRSP[:3]
    hid, _ = db.add_hypothesis(source="rdagent", family="generated", market_type="equity", title=f"lead-lag from {CRSP[0]}", rationale=f"uses {CRSP[1]}",
                               spec={"instruments": CRSP, "strategy": "generated", "universe": "crsp/sp500_1995"})
    manifests = [{"adapter": "crsp", "symbol": c.split(":")[1], "path": f"data/cache/crsp/{c.split(':')[1]}.parquet", "rows": 10} for c in few]
    eid = db.add_experiment(hid, engine="vector", fidelity="bars", strategy="generated", params={"anchor": CRSP[0], "basket": few}, instruments=CRSP,
                            interval="1d", start="2006-01-01", end="2016-01-01", status="ok", error=f"KeyError: '{CRSP[2]}'",
                            data_manifests=manifests + [{"adapter": "yahoo", "symbol": "SPY"}],
                            meta={"replication": True, "legs": few + ["alpaca:SPY"], "result": {"instruments": CRSP}})
    db.add_verdict(hid, "inconclusive", f"betas to each instrument {CRSP[0]} 0.20, {CRSP[1]} 0.10", best_experiment_id=eid,
                   details={"beta_to_each_instrument": {c: 0.1 for c in few}, "replication": {"instruments": CRSP, "universe": "crsp/sp500_1995"},
                            "deployment": {"config": {"instruments": few}}})
    other, _ = db.add_hypothesis(source="template", family="trend", market_type="etf", title="plain", rationale="r", spec={"instruments": ["alpaca:SPY"]})
    text = db.export_jsonl(tmp_path / "ledger.jsonl").read_text(encoding="utf-8")
    assert not re.search(r"crsp:\d+", text) and not re.search(r"1000[07]\.parquet|\"symbol\": \"100", text)
    lines = [json.loads(line) for line in text.splitlines()]
    first = lines[0]
    assert first["hypothesis"]["spec"]["instruments"] == "crsp:(30 instruments, licensed)"
    assert first["experiments"][0]["instruments"] == "crsp:(30 instruments, licensed)"
    assert first["experiments"][0]["params"] == {"anchor": "crsp:(licensed)", "basket": "crsp:(3 instruments, licensed)"}
    assert first["experiments"][0]["meta"]["legs"] == ["alpaca:SPY", "crsp:(3 instruments, licensed)"]
    assert first["experiments"][0]["data_manifests"] == [{"adapter": "yahoo", "symbol": "SPY"}, "crsp:(3 data files, licensed)"]
    assert first["verdict"]["details"]["beta_to_each_instrument"] == {"crsp:(3 instruments, licensed)": "withheld"}
    assert first["verdict"]["details"]["replication"]["universe"] == "crsp/sp500_1995"
    assert lines[1]["hypothesis"]["spec"] == {"instruments": ["alpaca:SPY"]}
    assert db.experiments(hid)[0]["instruments"] == CRSP                                       # the local database keeps the real ids
    plain = {"instruments": ["alpaca:SPY", "yahoo:TLT"], "betas": {"alpaca:SPY": 0.5}, "note": "crsp/sp500_1995 universe"}
    assert ledger_db.redact_licensed(plain) == plain and other
    db.close()


# ---- command line --------------------------------------------------------------------------------------------------------
def test_the_command_line_takes_a_universe_and_hands_crsp_to_its_cache_tool(monkeypatch):
    seen = []
    answer = {"recorded": True}
    monkeypatch.setattr(pipeline, "replicate", lambda lab, *a: seen.append(a) or answer)
    assert cli.main(["replicate", "7", "--universe", "crsp/sp500_1995"]) == 0
    assert seen[-1] == (7, None, None, None, "crsp/sp500_1995")
    answer["recorded"] = False                                                   # cannot be replicated / not testable: a failing exit
    assert cli.main(["replicate", "7", "--universe", "crsp/sp500_1995", "--start", "1996-01-01", "--end", "2001-01-01"]) == 1
    assert seen[-1] == (7, "1996-01-01", "2001-01-01", None, "crsp/sp500_1995")

    got = []
    fake = types.ModuleType("mqlab.sources.crsp_cache")
    fake.main = lambda argv: got.append(argv) or 5
    import mqlab.sources
    monkeypatch.setitem(sys.modules, "mqlab.sources.crsp_cache", fake)
    monkeypatch.setattr(mqlab.sources, "crsp_cache", fake, raising=False)
    assert cli.main(["crsp", "build", "--from", "file.csv"]) == 5 and got == [["build", "--from", "file.csv"]]
