"""Fixes from the pre-release audit, offline: what the model CLIs are started with, which model specs reach a command
line, which files a ledger row may make the lab read, the WRDS password file's permissions, the idea page's policy."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from mqlab import Lab, doctor, ideas_app, llm, paths, pipeline, settings
from mqlab.sources import wrds

ROOT = Path(__file__).resolve().parents[1]


# ---- the model CLIs get no data or mirror keys --------------------------------------------------------------------------
def test_the_cli_environment_drops_every_data_and_mirror_key_and_keeps_the_rest():
    env = {name: "x" for name, _, _ in doctor.KEYS} | {"PATH": "p", "HOME": "h", "APPDATA": "a", "OPENCODE_CONFIG": "c", "ANTHROPIC_API_KEY": "k",
                                                     "ALPACA_PAPER_URL": "u", "Tiingo_Api_Key": "mixed case", "WRDS_PASSWORD": "w"}
    kept = llm.child_env(env)
    for name, tier, _ in doctor.KEYS:                     # every variable .env.example lists (test_newcomer checks that list)
        assert (name in kept) == (tier == "model"), (name, tier)
    assert {"PATH", "HOME", "APPDATA", "OPENCODE_CONFIG", "ANTHROPIC_API_KEY", "MQLAB_LLM", "NVIDIA_API_KEY", "OPENROUTER_API_KEY"} <= set(kept)
    assert not {"ALPACA_PAPER_URL", "Tiingo_Api_Key", "WRDS_PASSWORD"} & set(kept)


class _Done:
    def __init__(self, stdout: bytes):
        self.returncode, self._out = 0, stdout
        self.pid = 1

    def communicate(self, data=None, timeout=None):
        return self._out, b""


@pytest.mark.parametrize("provider", ["claude", "opencode"])
def test_the_cli_sources_are_started_with_that_environment(monkeypatch, provider):
    seen = {}
    answer = (json.dumps({"is_error": False, "result": '{"ok": true}'}).encode() if provider == "claude"
              else (json.dumps({"type": "text", "part": {"text": '{"ok": true}'}}) + "\n").encode())

    def popen(command, **kwargs):
        seen.update(command=command, env=kwargs.get("env"))
        return _Done(answer)
    monkeypatch.setattr(llm.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(llm.subprocess, "Popen", popen)
    monkeypatch.setenv("ALPACA_API_SECRET", "data-secret")
    monkeypatch.setenv("TURSO_AUTH_TOKEN", "mirror-secret")
    monkeypatch.setenv("SEC_CONTACT_EMAIL", "someone@example.com")
    monkeypatch.setenv("OPENROUTER_API_KEY", "model-key")
    spec = "claude" if provider == "claude" else "opencode:opencode-go/some-model"
    assert llm.complete_json("say ok", spec=spec, timeout=5) == {"ok": True}
    env = seen["env"]
    assert env is not None and "PATH" in env and env["OPENROUTER_API_KEY"] == "model-key"
    assert not {"ALPACA_API_SECRET", "TURSO_AUTH_TOKEN", "SEC_CONTACT_EMAIL"} & set(env)
    assert os.environ["ALPACA_API_SECRET"] == "data-secret"                     # the lab's own environment is untouched


# ---- model specs that could not be passed to a cmd.exe command line safely ---------------------------------------------
def test_the_scheduled_models_and_the_defaults_still_parse():
    for spec in settings.load()["research"]["free_models"] + [llm.DEFAULT_OPENCODE, llm.DEFAULT_NVIDIA, "claude", "claude:opus-4",
                                                               "ollama:llama3.1:8b", "openrouter:meta-llama/llama-3.1-8b-instruct:free",
                                                               "mylab:org/model@v2+fp8", "nvidia:moonshotai/kimi-k3.1-pro"]:
        provider, model = llm.parse(spec)
        assert provider and (model or provider == "claude"), spec


@pytest.mark.parametrize("spec", ["opencode:a/b & calc", "claude;rm -rf", "nvidia:a b", 'x:"quoted"', "x:%PATH%", "x:a|b", "x:a^b", "x:a>b",
                                  "x:a<b", "x:a\nb", "x:modèle", "x:a(b)", "x:a!b", "x:a`b", "x:a$b"])
def test_a_spec_with_any_other_character_is_refused_without_repeating_it(spec, monkeypatch):
    monkeypatch.setattr(llm.subprocess, "Popen", lambda *a, **k: pytest.fail("a refused spec reached a command line"))
    with pytest.raises(llm.LLMError, match="may contain only letters, digits") as refused:
        llm.parse(spec)
    assert spec not in str(refused.value)
    with pytest.raises(llm.LLMError):
        llm.complete("hi", spec=spec, timeout=1)
    out = llm.describe(spec)                                  # the daily run's probe: refused in its result, never raised
    assert out["ok"] is False and "may contain only" in out["error"]


# ---- a code path read from the ledger may only point into experiments/generated/ ---------------------------------------
@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "experiments" / "generated").mkdir(parents=True)
    (root / "experiments" / "generated" / "abc.py").write_text("SIGNAL = 1\n", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("not for the page\n", encoding="utf-8")
    (root / "lab.toml").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(paths, "REPO_ROOT", root)
    monkeypatch.setattr(paths, "GENERATED_DIR", root / "experiments" / "generated")
    return root


OUTSIDE = ["../secret.txt", "experiments/generated/../../../secret.txt", "experiments/generated/../../lab.toml", "lab.toml",
           "experiments/generated", "experiments/generatedX/abc.py"]


def test_only_files_inside_experiments_generated_are_read(fake_repo, tmp_path):
    assert paths.generated_code_file("experiments/generated/abc.py").read_text(encoding="utf-8") == "SIGNAL = 1\n"
    for bad in OUTSIDE + [str(tmp_path / "secret.txt"), str((tmp_path / "secret.txt").resolve()), "", None]:
        with pytest.raises(ValueError):
            paths.generated_code_file(bad)


def test_the_idea_page_shows_no_code_from_outside_the_archive(fake_repo, tmp_path):
    rows = lambda p: [{"id": 1, "meta": {"code_path": p}}]  # noqa: E731
    assert ideas_app._code(rows("experiments/generated/abc.py"), 1) == "SIGNAL = 1\n"
    for bad in OUTSIDE + [str(tmp_path / "secret.txt")]:
        assert ideas_app._code(rows(bad), 1) is None, bad


def test_the_pipeline_refuses_code_from_outside_the_archive_with_a_clear_error(fake_repo, tmp_path):
    lab = Lab(db_path=str(tmp_path / "l.sqlite"))
    for k, bad in enumerate(["../secret.txt", str(tmp_path / "secret.txt")]):
        hid, _ = lab.db.add_hypothesis(source="llm-code", family="generated", market_type="x", title=f"t{k}", rationale="r", spec={"k": k})
        eid = lab.db.add_experiment(hid, engine="vector", fidelity="bars", strategy="generated", params={}, instruments=["yahoo:SPY"], interval="1d",
                                    start="2010-01-01", end="2020-01-01", status="ok", meta={"code_path": bad})
        lab.db.add_verdict(hid, "inconclusive", "r", best_experiment_id=eid)
        with pytest.raises(ValueError, match="outside experiments/generated/"):
            pipeline._archived_code(lab.db, hid)
        with pytest.raises(ValueError, match="outside experiments/generated/"):
            pipeline._frozen_weights(lab, {"kind": "generated", "code_path": bad, "params": {}, "gross_limit": 1.0}, None)
    assert pipeline._archived_code(lab.db, lab.db.add_hypothesis(source="x", family="x", market_type="x", title="none", rationale="r",
                                                                 spec={"none": 1})[0]) == (None, "")
    lab.db.close()


# ---- the WRDS password file ----------------------------------------------------------------------------------------------
def test_the_password_file_is_created_private_from_the_start(tmp_path, monkeypatch):
    target = tmp_path / "pgpass"
    monkeypatch.setattr(wrds, "pgpass_path", lambda: target)
    opened = []
    real_open = os.open

    def spy(path, flags, mode=0o777, *a, **k):
        opened.append((Path(path).name, flags, mode))
        return real_open(path, flags, mode, *a, **k)
    target.write_text("other:5432:db:u:p\n", encoding="utf-8")
    (tmp_path / "pgpass.tmp").write_text("a leftover", encoding="utf-8")
    monkeypatch.setattr(os, "chmod", lambda *a, **k: pytest.fail("permissions were set after the file was written"))
    monkeypatch.setattr(os, "open", spy)
    old = os.umask(0) if os.name != "nt" else None
    try:
        wrds._write_private(tmp_path / "pgpass.tmp", "x\n", posix=True)      # the POSIX branch, on any system
        assert opened == [("pgpass.tmp", os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)]
        assert (tmp_path / "pgpass.tmp").read_bytes() == b"x\n"
        opened.clear()
        wrds._write_pgpass_line("someone", "pa:ss")                         # the real call, on this system
    finally:
        if old is not None:
            os.umask(old)
    lines = target.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "other:5432:db:u:p" and lines[-1].endswith(":someone:pa\\:ss") and not (tmp_path / "pgpass.tmp").exists()
    if os.name != "nt":
        assert opened and opened[0][2] == 0o600 and (target.stat().st_mode & 0o777) == 0o600
    else:
        assert opened == []                                                   # Windows keeps writing it as before


# ---- the idea page ---------------------------------------------------------------------------------------------------------
CSP = ("<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
       "img-src data:\">")


def test_the_idea_page_allows_its_own_inline_script_and_style_and_no_network(tmp_path, monkeypatch):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    lab = Lab(db_path=str(tmp_path / "l.sqlite"))
    page = ideas_app.build(lab, tmp_path / "ideas.html").read_text(encoding="utf-8")
    assert page.count(CSP) == 1 and page.index(CSP) < page.index("<style>") < page.index("<script")
    template = Path(ideas_app.__file__).with_name("ideas_app.html").read_text(encoding="utf-8")
    for remote in ("http://", "https://", "src=", "@import", "url(", "fetch(", "XMLHttpRequest"):
        assert remote not in template, remote                                 # the page loads nothing from anywhere
    lab.db.close()
