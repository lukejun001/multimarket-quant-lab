"""A fresh clone starts from the published ledger (experiments/ledger.jsonl): loading it into an empty ledger, the lab
on a ledger loaded that way, `quickstart` reproducing a published result without recording anything, and the first
probe's progress lines. All offline."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from mqlab import Lab, adapters, doctor, ideas_app, pipeline, quickstart
from mqlab.experiments import generated, workflow
from mqlab.experiments.db import ExperimentDB, instrument_list
from mqlab.experiments.workflow import Trial
from tests.test_judge_rules import _result
from tests.test_newcomer import SECTORS, _prices

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "experiments" / "ledger.jsonl"


def _records(path: Path = PUBLISHED) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _ideas_sharing(records: list[dict], instruments: list[str], exclude: int | None = None) -> int:
    """The judge's count, computed from the file: ideas with a backtested (ok, not buy-and-hold) run on a shared asset."""
    mine = {workflow.asset_key(i) for i in instruments}
    return len({r["hypothesis"]["id"] for r in records for e in r["experiments"] if r["hypothesis"]["id"] != exclude
                and e["status"] == "ok" and e["strategy"] != "buy_and_hold" and mine & {workflow.asset_key(i) for i in instrument_list(e["instruments"])}})


def _copy(src: Path, dst: Path) -> Path:
    a, b = sqlite3.connect(src), sqlite3.connect(dst)
    try:
        a.backup(b)
    finally:
        a.close()
        b.close()
    return dst


@pytest.fixture(scope="module")
def seeded_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("seed") / "seeded.sqlite"
    db = ExperimentDB(path)
    db.import_jsonl(PUBLISHED)
    db.close()
    return path


@pytest.fixture
def seeded(seeded_file, tmp_path, monkeypatch):
    """A lab whose ledger was loaded from the published one (a copy per test); its data folder is the test's own."""
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MQLAB_PAPER_DIR", str(tmp_path / "paper"))
    lab = Lab(db_path=str(_copy(seeded_file, tmp_path / "ledger.sqlite")))
    yield lab
    lab.db.close()


# ---- loading -----------------------------------------------------------------------------------------------------------
def test_the_published_ledger_loads_and_exports_again_byte_for_byte(tmp_path):
    raw = PUBLISHED.read_bytes()
    db = ExperimentDB(tmp_path / "fresh.sqlite")
    info = db.import_jsonl(PUBLISHED)
    assert db.export_jsonl(tmp_path / "again.jsonl").read_bytes() == raw
    records = _records()
    assert info["ideas"] == len(records) == len(db.hypotheses()) and info["experiments"] == sum(len(r["experiments"]) for r in records)
    assert info["file"] == "experiments/ledger.jsonl" and info["sha256"] == hashlib.sha256(raw).hexdigest()
    assert [h["id"] for h in db.hypotheses()] == [r["hypothesis"]["id"] for r in records]                       # ids kept
    assert {e["id"] for e in db.experiments()} == {e["id"] for r in records for e in r["experiments"]}
    state = db.ledger_state()
    assert state["state"] == "seeded" and state["published_ideas"] == len(records) and state["judged_here"] == 0 and state["ideas_added_here"] == 0
    db.close()


def test_licensed_labels_and_every_exported_field_survive_a_second_round_trip(tmp_path):
    owner = ExperimentDB(tmp_path / "owner.sqlite")
    both = ["crsp:90101", "crsp:90102"]
    hid, _ = owner.add_hypothesis(source="rdagent", family="generated", market_type="equity", title="all licensed", rationale="r",
                                  spec={"instruments": both, "strategy": "generated"})
    eid = owner.add_experiment(hid, engine="vector", fidelity="bars", strategy="generated", params={"k": 1}, instruments=both, interval="1d",
                               start="2006-01-01", end=None, status="ok", metrics_full={"sharpe": 0.5}, costs={"fees": 1.25}, n_trades=12,
                               data_manifests=[{"adapter": "crsp", "kind": "bars", "interval": "1d", "path": "data/crsp/90101.parquet"}, {"adapter": "yahoo"}],
                               meta={"code_path": "experiments/generated/x.py", "betas": {"crsp:90101": 1.1, "yahoo:SPY": 0.2}})
    owner.add_verdict(hid, "inconclusive", "about crsp:90101", best_experiment_id=eid, n_trials=3, deflated_sharpe=0.5,
                      details={"beta_to_each_instrument": {"crsp:90101": 1.0}})
    mixed, _ = owner.add_hypothesis(source="llm-code", family="x", market_type="equity", title="mixed, never judged", rationale="r",
                                    spec={"instruments": ["crsp:90101", "yahoo:SPY"], "strategy": "generated"})
    owner.add_experiment(mixed, engine="vector", fidelity="bars", strategy="generated", params={}, instruments=["crsp:90101", "yahoo:SPY"],
                         interval="1d", start="2006-01-01", end="2016-01-01", status="error", error="boom")
    failed, _ = owner.add_hypothesis(source="template", family="x", market_type="etf", title="error", rationale="r", spec={"instruments": ["yahoo:SPY"]})
    owner.add_verdict(failed, "error", "every run failed", n_trials=1)
    first = owner.export_jsonl(tmp_path / "first.jsonl")
    assert not re.search(r"crsp:\d", first.read_text(encoding="utf-8"))                         # the export names no permno
    fresh = ExperimentDB(tmp_path / "fresh.sqlite")
    fresh.import_jsonl(first)
    assert fresh.export_jsonl(tmp_path / "second.jsonl").read_bytes() == first.read_bytes()
    loaded = fresh.experiments(hid)[0]
    assert loaded["instruments"] == "crsp:(2 instruments, licensed)" and instrument_list(loaded["instruments"]) == [loaded["instruments"]]
    assert loaded["data_manifests"] == [{"adapter": "yahoo"}, "crsp:(1 data files, licensed)"]   # an RD-Agent idea's export carries them
    assert fresh.latest_verdict(failed)["best_experiment_id"] is None and fresh.latest_verdict(mixed) is None
    assert workflow._prior_trials(fresh, ["crsp:(2 instruments, licensed)"]) == 1                # the label is one asset, counted
    assert workflow._prior_trials(fresh, ["yahoo:SPY"]) == 0                                     # a failed run is no trial
    assert workflow._prior_trials(fresh, ["crsp:90101"]) == 0                                    # and no permno is guessed behind it
    owner.close()
    fresh.close()


def test_loading_into_a_ledger_that_holds_anything_is_refused_and_ids_continue_after_the_loaded_ones(seeded, tmp_path):
    seed = seeded.db.seed_info()
    with pytest.raises(ValueError, match="not empty"):
        seeded.db.import_jsonl(PUBLISHED)
    assert seeded.db.seed_info() == seed
    hid, created = seeded.db.add_hypothesis(source="manual", family="trend", market_type="etf", title="new here", rationale="r",
                                            spec={"instruments": ["yahoo:SPY"], "strategy": "ts_momentum", "new": True})
    eid = seeded.db.add_experiment(hid, engine="vector", fidelity="bars", strategy="ts_momentum", params={}, instruments=["yahoo:SPY"],
                                   interval="1d", start="2010-01-01", end="2020-01-01", status="ok")
    vid = seeded.db.add_verdict(hid, "negative", "lost money")
    assert created and (hid, eid, vid) == (seed["max_hypothesis_id"] + 1, seed["max_experiment_id"] + 1, seed["max_verdict_id"] + 1)
    assert not seeded.db.imported(hid) and seeded.db.imported(seed["max_hypothesis_id"]) and not seeded.db.imported_experiment(eid)
    state = seeded.db.ledger_state()
    assert state["judged_here"] == 1 and state["ideas_added_here"] == 1
    other = ExperimentDB(tmp_path / "own.sqlite")                        # the owner's kind of ledger: ideas of its own, never loaded
    other.add_deployment(other.add_hypothesis(source="manual", family="x", market_type="x", title="t", rationale="r", spec={"a": 1})[0],
                         account="a", capital=1.0, config={}, baseline={})
    with pytest.raises(ValueError, match="not empty"):
        other.import_jsonl(PUBLISHED)
    assert other.seed_info() is None and other.ledger_state()["state"] == "own" and len(other.hypotheses()) == 1
    other.close()


def test_a_broken_export_loads_nothing(tmp_path):
    lines = PUBLISHED.read_text(encoding="utf-8").splitlines()
    db = ExperimentDB(tmp_path / "x.sqlite")
    bad = tmp_path / "bad.jsonl"
    bad.write_text("\n".join(lines[:50] + ["{not json"] + lines[50:]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 51 is not JSON"):
        db.import_jsonl(bad)
    bad.write_text("\n".join(lines[:50] + [lines[10]]) + "\n", encoding="utf-8")       # a duplicate id, found half-way through the writes
    with pytest.raises(ValueError, match="line 51 cannot be loaded.*nothing was loaded"):
        db.import_jsonl(bad)
    assert db.counts()["hypotheses"] == db.counts()["experiments"] == 0 and db.seed_info() is None and db.ledger_state()["state"] == "empty"
    db.close()


# ---- the lab on a loaded ledger -----------------------------------------------------------------------------------------
def test_the_judge_counts_the_loaded_ideas_as_earlier_trials_on_the_same_assets(seeded):
    expected = _ideas_sharing(_records(), SECTORS)
    assert expected >= 5                                                       # the sector ETFs have been tried before
    rng = np.random.default_rng(21)
    idea = {"source": "manual", "family": "trend", "market_type": "etf", "title": "a synthetic new idea on the sector ETFs", "rationale": "r",
            "spec": {"instruments": SECTORS, "strategy": "made_up", "grid": {"k": [1]}, "interval": "1d", "start": "2020-01-01", "end": "2022-09-27"}}
    out = workflow.judge_trials(seeded.db, idea, [Trial("buy_and_hold", {}, result=_result(rng.normal(0, 0.01, 1000))),
                                                  Trial("made_up", {"k": 1}, result=_result(0.0004 + rng.normal(0, 0.01, 1000)))])
    assert out["metrics"]["earlier_trials_sharing_an_instrument"] == expected and out["n_trials"] == expected + 1
    assert workflow.needed_sharpe(seeded.db, {"instruments": SECTORS, "interval": "1d", "start": "2000-01-01", "end": "2026-11-01"})["ideas_counted"] == expected + 2


def test_status_app_monitor_test_promote_and_export_work_on_a_loaded_ledger_without_re_running_anything(seeded, tmp_path, monkeypatch):
    def never(*a, **k):
        pytest.fail("an idea loaded from the published ledger was re-run")
    monkeypatch.setattr(workflow, "run_hypothesis", never)
    monkeypatch.setattr(generated, "run_generated", never)
    monkeypatch.setattr(pipeline, "engine_check", never)
    records, db = _records(), seeded.db
    assert pipeline.test(seeded) == {"tested": 0, "verdicts": {}, "skipped": [], "results": []}
    status = pipeline.status(seeded)
    assert status["ideas"] == len(records) and status["ledger"] == f"{len(records)} ideas from the published ledger, 0 judged here"
    page = ideas_app.collect(seeded)
    assert len(page["ideas"]) == len(records) and page["notice"] == status["ledger"]
    assert all(isinstance(i["instruments"], list) for i in page["ideas"])
    assert ideas_app.build(seeded, tmp_path / "ideas.html").read_text(encoding="utf-8").count('"id":') >= len(records)
    assert pipeline.monitor(seeded)["tests"] == 0
    promising = [r["hypothesis"]["id"] for r in records if r["verdict"]["verdict"] == "promising"]
    out = pipeline.promote(seeded)
    assert out["promoted"] == [] and sorted(s["hypothesis_id"] for s in out["skipped"]) == sorted(promising)
    assert all("loaded from the published ledger" in s["reason"] and "holdout" in s["reason"] and "--retest" in s["reason"] for s in out["skipped"])
    by_hand = pipeline.promote(seeded, [records[0]["hypothesis"]["id"]])                  # by id, whatever its verdict: refused the same way
    assert by_hand["promoted"] == [] and "loaded from the published ledger" in by_hand["skipped"][0]["reason"]
    assert db.deployments(status=None) == []
    assert len(db.prior_results(limit=None)) == len(records)                    # what the proposers are shown includes them
    assert db.export_jsonl(tmp_path / "again.jsonl").read_bytes() == PUBLISHED.read_bytes()


def test_an_empty_ledger_says_in_one_line_that_quickstart_loads_the_published_one(tmp_path, monkeypatch):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    lab = Lab(db_path=str(tmp_path / "empty.sqlite"))
    line = pipeline.status(lab)["ledger"]
    assert line.startswith("the ledger is empty: `python -m mqlab quickstart` loads the published one") and "\n" not in line
    assert ideas_app.open_app(lab, show=False)["ledger"] == line == ideas_app.collect(lab)["notice"]
    lab.db.add_hypothesis(source="manual", family="x", market_type="x", title="t", rationale="r", spec={"a": 1})
    assert "ledger" not in pipeline.status(lab) and ideas_app.collect(lab)["notice"] is None          # a ledger of one's own: unchanged
    lab.db.close()


def test_doctor_reports_the_ledger_state(seeded_file, tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setenv("MQLAB_DATA_DIR", str(data))
    empty = doctor._checkout()
    assert empty["ledger_state"] == "empty" and "quickstart" in empty["ledger"]
    data.mkdir(exist_ok=True)
    _copy(seeded_file, data / "experiments.sqlite")
    seeded = doctor._checkout()
    n = len(_records())
    assert seeded["ledger_state"] == "seeded" and seeded["ledger"] == f"{n} ideas from the published ledger, 0 judged here"
    assert seeded["ledger_ideas"] == seeded["ledger_judged"] == n


# ---- quickstart ---------------------------------------------------------------------------------------------------------
def _offline_prices(monkeypatch, lab):
    import requests
    monkeypatch.delenv("MQLAB_OFFLINE", raising=False)
    monkeypatch.setattr(requests, "get", lambda *a, **k: None)
    yahoo = adapters.get("yahoo")
    for s in SECTORS:
        monkeypatch.setitem(yahoo._meta, s.split(":")[1], {"instrumentType": "ETF", "currency": "USD"})
    closes = _prices(rows=2600)

    def panel(ids, start=None, end=None, interval="1d", field="close", refresh=False):
        frame = (closes if field != "volume" else closes * 0 + 1e7)[list(ids)].copy()
        frame.attrs["manifests"] = []
        return frame
    monkeypatch.setattr(lab, "panel", panel)


def _snapshot(db) -> dict:
    return {t: tuple(db.conn.execute(f"SELECT COUNT(*), MAX(id) FROM {t}").fetchone()) for t in ("hypotheses", "experiments", "verdicts")}


def test_quickstart_loads_the_published_ledger_and_reproduces_a_result_without_recording_it(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    lab = Lab(db_path=str(tmp_path / "q.sqlite"))
    _offline_prices(monkeypatch, lab)
    records = _records()
    spec = quickstart.the_idea()["spec"]
    [published] = [r for r in records if r["hypothesis"]["spec"] == spec]           # found by its spec
    first = quickstart.run(lab)
    text = capsys.readouterr().out
    assert first["reproduced"] and first["seeded"] == len(records) and first["ledger_unchanged"] and first["hypothesis_id"] == published["hypothesis"]["id"]
    assert first["published"]["verdict"] == published["verdict"]["verdict"] and first["verdict"] in ("promising", "inconclusive", "negative")
    assert first["n_trials"] == _ideas_sharing(records, SECTORS, exclude=published["hypothesis"]["id"]) + 1
    assert f"Loaded the published ledger: {len(records)} ideas already judged" in text and "`quickstart --empty` starts from nothing" in text
    for words in ("Published: " + published["verdict"]["verdict"].upper(), "Here today: ", "Why they can differ:", "Luck test: deflated Sharpe",
                  "Nothing was added to the ledger", "python -m mqlab app", "python -m mqlab backtest", "python -m mqlab submit"):
        assert words in text, words
    after_first = _snapshot(lab.db)
    assert after_first == {"hypotheses": (len(records), max(r["hypothesis"]["id"] for r in records)),
                           "experiments": (sum(len(r["experiments"]) for r in records), max(e["id"] for r in records for e in r["experiments"])),
                           "verdicts": (len(records), len(records))}
    again = quickstart.run(lab)                                                      # repeatable: the same answer, nothing added, nothing loaded
    text = capsys.readouterr().out
    assert again["seeded"] is None and "Loaded the published ledger" not in text and again["ledger_unchanged"]
    assert (again["verdict"], again["n_trials"], again["deflated_sharpe"]) == (first["verdict"], first["n_trials"], first["deflated_sharpe"])
    assert _snapshot(lab.db) == after_first and lab.db.ledger_state()["judged_here"] == 0
    assert lab.db.export_jsonl(tmp_path / "ledger.jsonl").read_bytes() == PUBLISHED.read_bytes()
    assert not list(Path(__import__("tempfile").gettempdir()).glob("mqlab-reproduce-*/ledger-copy.sqlite"))          # the copy is gone
    lab.db.close()


def test_quickstart_without_network_loads_nothing(tmp_path, monkeypatch):
    import requests

    def refuse(*a, **k):
        raise requests.ConnectionError("down")
    monkeypatch.delenv("MQLAB_OFFLINE", raising=False)
    monkeypatch.setattr(requests, "get", refuse)
    lab = Lab(db_path=str(tmp_path / "q.sqlite"))
    with pytest.raises(quickstart.QuickstartError, match="no network"):
        quickstart.run(lab)
    assert lab.db.ledger_state()["state"] == "empty" and lab.db.seed_info() is None
    lab.db.close()


def test_quickstart_with_a_broken_published_ledger_says_so_in_one_line_and_loads_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    lab = Lab(db_path=str(tmp_path / "q.sqlite"))
    _offline_prices(monkeypatch, lab)
    bad = tmp_path / "ledger.jsonl"
    bad.write_text(PUBLISHED.read_text(encoding="utf-8").splitlines()[0][:-5] + "\n", encoding="utf-8")       # cut short
    with pytest.raises(quickstart.QuickstartError, match="not a ledger export.*Nothing was loaded"):
        quickstart.run(lab, published=bad)
    assert lab.db.ledger_state()["state"] == "empty" and lab.db.seed_info() is None
    lab.db.close()


def test_quickstart_on_a_ledger_of_ones_own_loads_nothing_and_judges_as_before(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    lab = Lab(db_path=str(tmp_path / "own.sqlite"))
    lab.db.add_hypothesis(source="manual", family="x", market_type="x", title="mine", rationale="r", spec={"instruments": ["yahoo:SPY"]})
    _offline_prices(monkeypatch, lab)
    out = quickstart.run(lab)
    assert out["fresh"] and not out["reproduced"] and lab.db.seed_info() is None and len(lab.db.hypotheses()) == 2
    assert "Loaded the published ledger" not in capsys.readouterr().out
    lab.db.close()


def test_quickstart_empty_on_an_empty_ledger_starts_from_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    lab = Lab(db_path=str(tmp_path / "e.sqlite"))
    _offline_prices(monkeypatch, lab)
    out = quickstart.run(lab, empty=True)
    assert out["fresh"] and lab.db.seed_info() is None and len(lab.db.hypotheses()) == 1 and out["verdict"]
    assert "Recorded in this checkout's ledger" in capsys.readouterr().out
    lab.db.close()


# ---- the first probe says what it is doing ------------------------------------------------------------------------------
def test_the_probe_reports_progress_on_stderr_only_when_it_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MQLAB_RESEARCH_TESTABLE_ONLY", "true")
    monkeypatch.setenv("MQLAB_RESEARCH_HORIZON", "any")
    fake = {f"yahoo/u{k}": {"instruments": [f"yahoo:S{k}"], "interval": "1d", "start": "2010-01-01", "end": None} for k in range(3)}
    monkeypatch.setattr(workflow, "available_universes", lambda adapter_ids=None: {k: dict(v) for k, v in fake.items()})
    probed = []
    monkeypatch.setattr(pipeline, "probe_universe", lambda lab, u: probed.append(u["instruments"][0]) or ("" if u["instruments"][0] != "yahoo:S1" else "stale"))
    lab = Lab(db_path=str(tmp_path / "l.sqlite"))
    cold = pipeline.research_universes(lab)
    out = capsys.readouterr()
    assert out.out == "" and out.err.splitlines() == ["probing 1/3 yahoo/u0", "probing 2/3 yahoo/u1", "probing 3/3 yahoo/u2"]
    warm = pipeline.research_universes(lab)                                          # the 12-hour memory: nothing probed, nothing said
    out = capsys.readouterr()
    assert out.out == out.err == "" and len(probed) == 3 and warm == cold and sorted(cold[0]) == ["yahoo/u0", "yahoo/u2"]
    pipeline.research_universes(lab, universe="yahoo/u2", refresh=True)
    assert capsys.readouterr().err == "probing 1/1 yahoo/u2\n"
    lab.db.close()
