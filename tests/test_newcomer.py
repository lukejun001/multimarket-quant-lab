"""What a new user meets first, offline: the template for one's own idea, `submit` without a model or Docker, `ideate`
saying at once what is missing, one-line errors, a console that cannot show every character, `doctor` and `quickstart`."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mqlab import Lab, adapters, cli, doctor, llm, pipeline, quickstart
from mqlab.costs import CostModel
from mqlab.api import BacktestInputs
from mqlab.experiments import behaviour, generated, proposers, workflow
from tests.test_sandbox_large_panel import FakeDocker

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "examples" / "my_first_idea.py"
SECTORS = [f"yahoo:{s}" for s in ("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY")]


def _prices(rows: int = 1500, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2015-01-02", periods=rows, tz="UTC", name="ts")
    return pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, (rows, len(SECTORS))), axis=0)), index=index, columns=SECTORS)


@pytest.fixture
def offline_docker(monkeypatch, tmp_path):
    """The container's own entry script, run in this process (see test_sandbox_large_panel). Only the test's own files run."""
    import tempfile
    monkeypatch.setattr(generated, "ensure_image", lambda: None)
    monkeypatch.setattr(generated.subprocess, "Popen", FakeDocker)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    FakeDocker.runs = []


@pytest.fixture
def no_keys(monkeypatch):
    """No .env and no keys, whatever this machine has."""
    monkeypatch.setattr(adapters.base, "load_env", lambda: None)
    monkeypatch.setattr("mqlab.paths.load_env", lambda: None)
    monkeypatch.setattr(llm, "load_env", lambda: None)
    for name, _, _ in doctor.KEYS:
        monkeypatch.delenv(name, raising=False)


# ---- the template a person copies ------------------------------------------------------------------------------------
def test_the_template_passes_the_labs_own_checks(offline_docker):
    [idea] = pipeline.read_ideas(TEMPLATE)
    universes = workflow.available_universes(["yahoo"])
    proposal = proposers.check_proposal(idea, universes, set())                       # universe, instruments, title, reason
    assert proposal["universe"] == "yahoo/us_sector_etfs" and proposal["instruments"] == SECTORS
    code = proposers.extract_code(idea)
    prices = _prices()
    data = BacktestInputs(prices, None, None, {i: CostModel(half_spread_bps=1.0, slippage_bps=1.0) for i in SECTORS}, {i: 1.0 for i in SECTORS},
                          252.0, "1d", {"open": prices, "high": prices, "low": prices, "calendar": pd.DataFrame(index=prices.index),
                                        "context": pd.DataFrame(index=prices.index)})
    trials = generated.checked_signals(code, data)                                     # the look-ahead check: re-run on cut histories
    assert [t["params"] for t in trials] == [{"lookback": 126}, {"lookback": 252}]
    assert not [t["error"] for t in trials if "error" in t]
    frames = [pd.DataFrame(generated.cap_weights(t["weights"], 1.0), index=prices.index, columns=SECTORS) for t in trials]
    reports = [behaviour.describe(f, data, t["params"]) for f, t in zip(frames, trials)]
    assert behaviour.problem(reports, int(workflow.DEFAULT_THRESHOLDS["min_trades"]), 0.25) == ""     # trades enough, costs little
    assert all(abs(f.dropna(how="all").abs().sum(axis=1) - 1.0).max() < 1e-9 for f in frames)        # fully invested on each rebalance


def test_reading_an_idea_file_never_runs_it(tmp_path):
    marker = tmp_path / "ran.txt"
    py = tmp_path / "idea.py"
    py.write_text(f'IDEA = {{"title": "t", "reason": "r", "universe": "yahoo/us_sector_etfs", "instruments": "all"}}\n'
                  f'open(r"{marker}", "w").write("x")\nPARAM_GRID = {{}}\n', encoding="utf-8")
    [idea] = pipeline.read_ideas(py)
    assert not marker.exists() and idea["title"] == "t" and idea["code"].startswith("IDEA")
    py.write_text('IDEA = dict(title="t")\n', encoding="utf-8")
    with pytest.raises(ValueError, match="plain dict literal"):
        pipeline.read_ideas(py)
    py.write_text("PARAM_GRID = {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no top-level IDEA"):
        pipeline.read_ideas(py)
    js = tmp_path / "ideas.json"
    js.write_text(json.dumps([{"title": "a"}, {"title": "b"}]), encoding="utf-8")
    assert [i["title"] for i in pipeline.read_ideas(js)] == ["a", "b"]
    js.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        pipeline.read_ideas(js)
    with pytest.raises(ValueError, match="no such file"):
        pipeline.read_ideas(tmp_path / "missing.py")


# ---- submit ----------------------------------------------------------------------------------------------------------
def test_submit_without_docker_refuses_before_anything_is_recorded(tmp_path, monkeypatch):
    def down():
        raise generated.SandboxError("Docker is unavailable")
    monkeypatch.setattr(generated, "ensure_image", down)
    monkeypatch.setattr(pipeline, "research_universes", lambda *a, **k: pytest.fail("nothing may be probed without the sandbox"))
    lab = Lab(db_path=str(tmp_path / "x.sqlite"))
    with pytest.raises(RuntimeError, match="Docker"):
        pipeline.submit(lab, pipeline.read_ideas(TEMPLATE))
    assert lab.db.hypotheses() == []


def _submit_stubs(monkeypatch, judged: list):
    universe_ = workflow.available_universes(["yahoo"])["yahoo/us_sector_etfs"]
    monkeypatch.setattr(generated, "ensure_image", lambda: None)
    monkeypatch.setattr(pipeline, "research_universes", lambda lab, universe=None, **k: ({"yahoo/us_sector_etfs": dict(universe_)}, []))
    monkeypatch.setattr(generated, "run_generated", lambda lab, hypothesis, code, revise, attempts=1: judged.append(hypothesis) or
                        {"hypothesis_id": 1, "title": hypothesis["title"], "source": hypothesis["source"], "verdict": "negative", "reason": "stub"})


def test_submit_with_no_model_skips_the_mechanism_check_and_says_so(tmp_path, monkeypatch, no_keys):
    judged = []
    _submit_stubs(monkeypatch, judged)

    def none():
        raise llm.LLMError("no LLM source found")
    monkeypatch.setattr(llm, "default_spec", none)
    monkeypatch.setattr(llm, "complete_json", lambda *a, **k: pytest.fail("no model may be called"))
    lab = Lab(db_path=str(tmp_path / "x.sqlite"))
    lab.db.add_hypothesis(source="template", family="trend", market_type="etf", title="momentum on sector etfs",
                          rationale="sector momentum monthly rotation strongest sectors", spec={"instruments": SECTORS, "strategy": "ts_momentum"})
    out = pipeline.submit(lab, pipeline.read_ideas(TEMPLATE))
    assert out["judged"] == 1 and out["refused"] == [] and "skipped" in out["novelty_check"] and "no model configured" in out["novelty_check"]
    assert judged[0]["spec"]["universe"] == "yahoo/us_sector_etfs"
    out = pipeline.submit(lab, [{**pipeline.read_ideas(TEMPLATE)[0], "title": "another title"}], use_llm=False)
    assert "--no-llm" in out["novelty_check"]
    out = pipeline.submit(lab, [{**pipeline.read_ideas(TEMPLATE)[0], "universe": "nowhere/x"}])
    assert out["judged"] == 0 and "universe must be one of" in out["refused"][0]["reason"]


# ---- ideate says what is missing before probing anything -------------------------------------------------------------
def test_ideate_names_a_missing_model_or_sandbox_before_probing(tmp_path, monkeypatch, no_keys):
    monkeypatch.setattr(pipeline, "research_universes", lambda *a, **k: pytest.fail("probed before saying what is missing"))

    def none():
        raise llm.LLMError("no LLM source found")
    monkeypatch.setattr(llm, "default_spec", none)
    lab = Lab(db_path=str(tmp_path / "x.sqlite"))
    for proposer in ("spec", "code"):
        with pytest.raises(RuntimeError, match="needs a model"):
            pipeline.ideate(lab, proposer, 1)

    def down():
        raise generated.SandboxError("Docker is unavailable")
    monkeypatch.setattr(generated, "ensure_image", down)
    with pytest.raises(RuntimeError, match="Docker"):
        pipeline.ideate(lab, "code", 1, llm="ollama:any")


# ---- the command line ------------------------------------------------------------------------------------------------
def test_errors_are_one_line_with_the_fix(monkeypatch, capsys, no_keys, tmp_path):
    monkeypatch.delenv("MQLAB_DEBUG", raising=False)
    assert cli.main(["backtest", "ts_momentum", "alpaca:SPY"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: alpaca: missing credential(s): ALPACA_API_KEY, ALPACA_API_SECRET") and ".env.example" in err and "Traceback" not in err
    assert cli.main(["backtest", "momentum", "yahoo:SPY"]) == 1 and "unknown strategy 'momentum'" in capsys.readouterr().err

    def none():
        raise llm.LLMError("no LLM source found")
    monkeypatch.setattr(llm, "default_spec", none)
    assert cli.main(["llm"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and "optional" in out["error"]
    assert cli.main(["submit", str(tmp_path / "missing.py")]) == 1 and "no such file" in capsys.readouterr().out


def test_a_console_that_cannot_show_a_character_does_not_crash(monkeypatch):
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    cli._safe_console()
    print("costs ≤ 5 bp → fine")                      # neither character exists in cp1252
    stream.flush()
    assert raw.getvalue().startswith(b"costs \\u2264 5 bp \\u2192 fine")


def test_help_lists_every_command_with_a_description(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    text = capsys.readouterr().out
    for command in ("doctor", "quickstart", "submit", "universes", "schedule", "wrds"):
        assert command in text
    assert "Start here." in text


# ---- doctor ----------------------------------------------------------------------------------------------------------
def test_doctor_names_keys_never_values_and_groups_the_universes(monkeypatch, no_keys, capsys):
    monkeypatch.setattr(doctor, "_docker", lambda: {"installed": False, "running": False, "needed_for": "x", "fix": "install Docker"})
    monkeypatch.setenv("TIINGO_API_KEY", "VALUE-THAT-MUST-NOT-APPEAR")
    monkeypatch.setenv("MQLAB_LLM", "provider:model-name-from-env")
    assert doctor.main(["--offline"]) == 0
    text = capsys.readouterr().out
    assert "TIINGO_API_KEY" in text and "VALUE-THAT-MUST-NOT-APPEAR" not in text and "model-name-from-env" not in text
    assert doctor.main(["--offline", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert "VALUE-THAT-MUST-NOT-APPEAR" not in json.dumps(report) and "model-name-from-env" not in json.dumps(report)
    u = report["universes"]
    alpaca = u["needs_free_key"]["ALPACA_API_KEY + ALPACA_API_SECRET"]["universes"]
    assert len(alpaca) == 7 and all(k.startswith("alpaca/") for k in alpaca)
    assert "tiingo/long_history" in u["works_now"]                                   # its key is set (the value is never shown)
    research = [k for k in u["works_now"] + u["closed_by_lab_toml"] + list(u["cannot_run_here"])  # e.g. tcg_cards without 7z/bsdtar
                if not k.startswith("crsp")]                                                    # a licensed CRSP cache may exist here
    assert all(why for why in u["cannot_run_here"].values())
    assert len(research) == 41                                                      # 40 keyless + Tiingo
    assert "crsp/sp500_pit" in u["needs_institutional_account"] or any(x.startswith("crsp") for x in u["works_now"])
    assert report["network"]["checked"] is False and report["keyless_path_ok"] is True


def test_doctor_with_no_network_says_so_and_fails(monkeypatch, no_keys):
    import requests

    def refuse(*a, **k):
        raise requests.ConnectionError("down")
    monkeypatch.delenv("MQLAB_OFFLINE", raising=False)
    monkeypatch.setattr(requests, "get", refuse)
    monkeypatch.setattr(doctor, "_docker", lambda: {"installed": True, "running": True, "sandbox_image": "built"})
    report = doctor.check()
    assert report["network"]["ok"] is False and report["keyless_path_ok"] is False and "internet connection" in report["next_step"]


def test_doctor_old_python_on_macos_names_the_install_route(monkeypatch):
    monkeypatch.setattr(doctor, "MIN_PYTHON", (3, 99))
    monkeypatch.setattr(doctor.platform, "system", lambda: "Darwin")
    report = doctor._python()
    assert report["ok"] is False and "python.org" in report["fix"] and "brew install python@3.12" in report["fix"]
    monkeypatch.setattr(doctor.platform, "system", lambda: "Linux")
    assert "brew install" not in doctor._python()["fix"]                 # the macOS route is only offered on macOS


def test_the_env_example_lists_exactly_the_keys_the_doctor_knows():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    names = {line.lstrip("# ").split("=", 1)[0] for line in text.splitlines()
             if "=" in line and line.lstrip("# ")[:1].isupper() and " " not in line.lstrip("# ").split("=", 1)[0]}
    names -= {"MQLAB_LLM_MYLAB_BASE_URL", "MQLAB_LLM_MYLAB_API_KEY", "RDAGENT_CHAT_MODEL", "RDAGENT_EMBEDDING_MODEL", "RDAGENT_API_BASE", "RDAGENT_WSL_DISTRO"}
    assert names == {n for n, _, _ in doctor.KEYS}
    assert text.startswith("# NOTHING IN THIS FILE IS REQUIRED")
    assert all(line.endswith("=") for line in text.splitlines() if "=" in line and not line.startswith("#"))       # no value is filled in


# ---- schedule --------------------------------------------------------------------------------------------------------
def test_schedule_on_other_systems_prints_valid_quoted_cron_lines(monkeypatch, tmp_path):
    from pathlib import PurePosixPath
    from mqlab import schedule
    root = PurePosixPath("/home/user name/mqlab")
    monkeypatch.setattr(schedule, "REPO_ROOT", root)
    monkeypatch.setattr(schedule, "_folder", lambda: root / "data" / "schedule")
    monkeypatch.setattr(schedule.os, "name", "posix")
    monkeypatch.setattr(schedule.subprocess, "run", lambda *a, **k: pytest.fail("nothing may be installed here"))
    out = schedule.install(15)
    paper, research = out["crontab"]
    assert out["installed"] is False and "crontab -e" in out["note"]
    assert paper.startswith("*/15 * * * * cd '/home/user name/mqlab' && ") and research.startswith("0 * * * * cd '/home/user name/mqlab' && ")
    assert ">> '/home/user name/mqlab/data/schedule/research_daily.log' 2>&1" in research and "-m mqlab daily" in research
    assert schedule._cron_when(5) == "*/5 * * * *" and schedule._cron_when(120) == "0 */2 * * *"


def test_windows_schedule_never_takes_over_another_checkouts_tasks(monkeypatch, tmp_path):
    from mqlab import schedule
    monkeypatch.setattr(schedule.os, "name", "nt")
    monkeypatch.setattr(schedule, "_folder", lambda: tmp_path)
    calls = []

    class Done:
        def __init__(self, code, out=""):
            self.returncode, self.stdout, self.stderr = code, out, ""

    def run(command, **kwargs):
        calls.append(command[:2])
        if command[:2] == ["schtasks", "/Query"]:
            return Done(0, 'Task To Run: conhost.exe --headless "D:\\other\\mqlab\\data\\schedule\\paper_step.cmd"')
        return Done(0)
    monkeypatch.setattr(schedule.subprocess, "run", run)
    out = schedule.install(15)
    assert out["ok"] is False and out["tasks_of_another_checkout"] == ["mqlab-paper", "mqlab-research"]
    assert all(c == ["schtasks", "/Query"] for c in calls)                          # nothing was created
    assert schedule.status()["mqlab-paper"]["installed"] is False
    assert "left alone" in schedule.remove()["tasks"]["mqlab-paper"] and ["schtasks", "/Delete"] not in calls


# ---- quickstart ------------------------------------------------------------------------------------------------------
def test_quickstart_offline_or_without_network_says_why_in_one_line_and_records_nothing(monkeypatch, tmp_path):
    import requests
    lab = Lab(db_path=str(tmp_path / "q.sqlite"))
    monkeypatch.setenv("MQLAB_OFFLINE", "1")
    with pytest.raises(quickstart.QuickstartError, match="MQLAB_OFFLINE"):
        quickstart.run(lab)
    monkeypatch.delenv("MQLAB_OFFLINE")

    def refuse(*a, **k):
        raise requests.ConnectionError("down")
    monkeypatch.setattr(requests, "get", refuse)
    with pytest.raises(quickstart.QuickstartError, match="no network"):
        quickstart.run(lab)
    assert lab.db.hypotheses() == []


def test_quickstart_empty_judges_once_and_explains(monkeypatch, tmp_path, capsys):
    """`quickstart --empty`: one new idea in an empty ledger, recorded (the seeded path is in test_seeded_ledger)."""
    import requests
    monkeypatch.delenv("MQLAB_OFFLINE", raising=False)
    monkeypatch.setattr(requests, "get", lambda *a, **k: None)
    yahoo = adapters.get("yahoo")
    for s in SECTORS:
        monkeypatch.setitem(yahoo._meta, s.split(":")[1], {"instrumentType": "ETF", "currency": "USD"})
    closes = _prices(rows=2600)
    lab = Lab(db_path=str(tmp_path / "q.sqlite"))

    def panel(ids, start=None, end=None, interval="1d", field="close", refresh=False):
        frame = (closes if field != "volume" else closes * 0 + 1e7)[list(ids)].copy()
        frame.attrs["manifests"] = []
        return frame
    monkeypatch.setattr(lab, "panel", panel)
    first = quickstart.run(lab, empty=True)
    text = capsys.readouterr().out
    assert first["fresh"] and first["verdict"] in ("promising", "inconclusive", "negative") and len(lab.db.hypotheses()) == 1
    assert "Verdict:" in text and "Next steps:" in text and "python -m mqlab submit" in text
    again = quickstart.run(lab, empty=True)
    assert not again["fresh"] and again["verdict"] == first["verdict"] and len(lab.db.rows("SELECT id FROM verdicts")) == 1   # never judged twice
    assert "Already judged" in capsys.readouterr().out
    assert quickstart.the_idea()["spec"] == next(h for h in workflow.template_hypotheses(["yahoo"])
                                                 if h["title"] == "ts_momentum on yahoo/us_sector_etfs")["spec"]
