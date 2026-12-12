"""The idea browser (`python -m mqlab app`): one page built from the ledger. Offline."""
import json
import re

import pytest

from mqlab import Lab, ideas_app, pipeline


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setenv("MQLAB_PAPER_DIR", str(tmp_path / "paper"))
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MQLAB_ACCESS_CLOSED_VENUES", "hyperliquid")
    lab = Lab(db_path=str(tmp_path / "experiments.sqlite"))
    yield lab
    lab.db.close()


def _idea(lab, title, instruments, interval, verdict, reason, details, **experiment):
    hid, _ = lab.db.add_hypothesis(source="llm-code", family="generated", market_type="etf", title=title, rationale="why it should work",
                                   spec={"instruments": instruments, "interval": interval, "start": "2020-01-01", "end": "2026-01-01", "universe": "x/u", "title": title})
    eid = lab.db.add_experiment(hid, engine="vector", fidelity="bars", strategy="generated", params={"k": 2}, instruments=instruments, interval=interval,
                                start="2020-01-01", end="2026-01-01", status="ok", n_trades=experiment.get("n_trades", 40),
                                metrics_full={"sharpe": 9.99, "total_return": 0.999}, metrics_train={"sharpe": 1.5}, metrics_test={"sharpe": 1.1, "total_return": 0.04},
                                costs={"fees": 100.0, "spread_slippage_impact": 400.0}, meta={"capital": 50_000.0, "holdout": {"sharpe": 7.77, "total_return": 0.777}})
    lab.db.add_verdict(hid, verdict, reason, best_experiment_id=eid, n_trials=12, deflated_sharpe=details.pop("dsr", None), details=details)
    return hid


def test_collect_gives_every_idea_its_verdict_checks_and_runs_without_the_locked_holdout(lab):
    judged = {"best_test_sharpe": 1.1, "best_test_return": 0.04, "sharpe_after_removing_market_exposure": -0.2, "share_of_parameter_sets_profitable_oos": 0.75,
              "average_holding_bars": 3.0, "holding_limit_bars": 24.0, "best_params": {"k": 2}, "holdout": {"sharpe": 7.77},
              "thresholds": {"promising_dsr": 0.95, "min_trades": 10, "min_stability": 0.5}, "dsr": 0.4}
    first = _idea(lab, "Hourly idea", ["alpaca:SPY"], "1h", "inconclusive", "not distinguishable from luck", dict(judged))
    second = _idea(lab, "Carry </script><script>alert(1)</script>", ["binance_spot:BTCUSDT", "hyperliquid:BTC"], "1d", "negative", "lost money", {"dsr": float("nan")})
    lab.db.add_hypothesis(source="template", family="trend", market_type="etf", title="Never run", rationale="r", spec={"instruments": ["x:A"], "interval": "1d", "strategy": "ts_momentum"})
    lab.db.add_verdict(first, "negative", "did not replicate", n_trials=13, deflated_sharpe=0.4, best_experiment_id=lab.db.experiments(first)[0]["id"],
                       details={**judged, "replication": {"replicated": False, "sharpe": -0.15, "t_stat": -0.5, "days": 2473}})
    lab.db.add_deployment(first, account="idea-1-1", capital=50_000.0, config={}, baseline={"test_sharpe": 1.1})
    data = ideas_app.collect(lab)
    by_id = {i["id"]: i for i in data["ideas"]}
    assert len(by_id) == 3 and [i["verdict"] for i in data["ideas"]] == ["negative", "negative", "untested"]
    a, b = by_id[first], by_id[second]
    assert a["intraday"] and not b["intraday"] and b["closed_venues"] == ["hyperliquid"] and a["closed_venues"] == []
    assert (a["oos_sharpe"], a["deflated_sharpe"], a["best_trades"], a["best_params"]) == (1.1, 0.4, 40, {"k": 2})
    assert [(c["ok"], c["name"].split(",")[0]) for c in a["checks"]] == [(True, "Made money out of sample"), (True, "Traded at least 10 times"), (False, "Unlikely to be luck"),
                                                                         (False, "Still makes money after removing exposure to the market"),
                                                                         (True, "At least half of the parameter settings made money"),
                                                                         (True, "Positions are closed within a day (day-trading focus)"),
                                                                         (False, "Held up when re-run once on data it was not developed on")]
    assert [v["verdict"] for v in a["history"]] == ["inconclusive", "negative"] and a["replication"]["replicated"] is False and a["replication"]["days"] == 2473
    assert a["forward"][0]["account"] == "idea-1-1" and a["forward"][0]["marks"] == 0 and a["forward"][0]["return"] is None
    run = a["trials"][0]
    assert (run["trades"], run["train_sharpe"], run["test_sharpe"], run["costs_share"]) == (40, 1.5, 1.1, 0.01)
    assert b["deflated_sharpe"] is None and b["checks"] == [] and by_id[3]["trials"] == [] and by_id[3]["reason"] == "not tested yet"
    text = json.dumps(data)                                   # the locked part of the sample, and the whole-sample figures that contain it, never reach the page
    assert "7.77" not in text and "0.777" not in text and "9.99" not in text and "0.999" not in text and "holdout" not in text


def test_build_writes_one_self_contained_page_that_model_text_cannot_break_out_of(lab, tmp_path):
    _idea(lab, "Carry </script><script>alert(1)</script>", ["x:A"], "1d", "negative", "lost <b>money</b>", {"dsr": float("nan")})
    page = ideas_app.build(lab)
    html = page.read_text(encoding="utf-8")
    assert page == tmp_path / "data" / "app" / "ideas.html" and html.startswith("<!DOCTYPE html>") and "__DATA__" not in html
    assert html.count("</script>") == 2 and "alert(1)" in html                    # the title is there, as data, with its angle brackets escaped
    assert not re.search(r"""(src|href)\s*=\s*["']https?:""", html)                # nothing is loaded from the network
    payload = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1))
    assert payload["ideas"][0]["title"] == "Carry </script><script>alert(1)</script>" and payload["ideas"][0]["reason"] == "lost <b>money</b>"
    assert "innerHTML" not in html                                               # the page writes ledger text as text, never as markup
    assert ideas_app.open_app(lab, show=False) == {"page": str(page), "opened_in_browser": False, "ideas": 1, "note": ideas_app.open_app(lab, show=False)["note"]}


def test_the_scheduled_monitor_step_keeps_the_page_current(lab, tmp_path):
    _idea(lab, "One idea", ["x:A"], "1d", "negative", "lost money", {})
    pipeline.monitor(lab)
    assert "One idea" in (tmp_path / "data" / "app" / "ideas.html").read_text(encoding="utf-8")
