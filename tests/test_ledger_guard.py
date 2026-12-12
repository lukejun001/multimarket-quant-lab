"""`ledger` refuses to replace the published ledger with a smaller one; `app --out` and `app --published`. Made-up data in
temp directories only. Offline."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from mqlab import Lab, cli, ideas_app
from mqlab.experiments import db as dbmod
from mqlab.experiments.db import ExperimentDB, published_ideas

ROOT = Path(__file__).resolve().parents[1]


def _fill(db: ExperimentDB, n: int, first: int = 0) -> None:
    for i in range(first, first + n):
        db.add_hypothesis(source="template", family="trend", market_type="etf", title=f"Made-up idea {i}", rationale="r",
                          spec={"instruments": [f"x:A{i}"], "interval": "1d", "strategy": "ts_momentum", "title": f"Made-up idea {i}"})


def _lines(path: Path, n: int) -> None:
    path.write_text("".join(json.dumps({"filler": i}) + "\n" for i in range(n)) + "\n", encoding="utf-8")   # a blank line is not an idea


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A fake repo's experiments folder (the default export target) and the user's own data folder."""
    exp = tmp_path / "experiments"
    exp.mkdir()
    monkeypatch.setattr(dbmod, "EXPERIMENTS_DIR", exp)
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MQLAB_PAPER_DIR", str(tmp_path / "paper"))
    return exp / "ledger.jsonl"


@pytest.fixture
def db(tmp_path):
    db = ExperimentDB(tmp_path / "mine.sqlite")
    yield db
    db.close()


def test_a_smaller_ledger_does_not_replace_the_larger_default_file(home, db):
    _lines(home, 5)
    _fill(db, 2)
    before = home.read_bytes()
    with pytest.raises(ValueError, match=r"has 5 ideas and your ledger has 2.*smaller one.*--force"):
        db.export_jsonl(allow_shrink=False)
    assert home.read_bytes() == before


def test_force_and_the_default_keyword_replace_it(home, db):
    _lines(home, 5)
    _fill(db, 2)
    db.export_jsonl(allow_shrink=True)                                 # what every other caller does today
    assert published_ideas(home) == 2
    _lines(home, 5)
    assert db.export_jsonl() == home and published_ideas(home) == 2


def test_an_equal_or_larger_ledger_missing_file_or_explicit_path_is_never_refused(home, db, tmp_path):
    _fill(db, 3)
    db.export_jsonl(allow_shrink=False)                                # no file yet
    assert published_ideas(home) == 3
    db.export_jsonl(allow_shrink=False)                                # equal
    _fill(db, 1, first=3)
    db.export_jsonl(allow_shrink=False)                                # larger
    assert published_ideas(home) == 4
    _lines(home, 50)
    other = tmp_path / "out" / "mine.jsonl"
    other.parent.mkdir()
    _lines(other, 50)
    assert db.export_jsonl(other, allow_shrink=False) == other and published_ideas(other) == 4   # an explicit path is never refused
    assert published_ideas(home) == 50


def test_the_ledger_command_refuses_in_one_line_and_force_overrides(home, tmp_path, capsys):
    ExperimentDB(tmp_path / "data" / "experiments.sqlite").close()      # the user's own, empty ledger
    lab = Lab()
    _fill(lab.db, 1)
    lab.db.close()
    _lines(home, 4)
    assert cli.main(["ledger"]) == 1
    err = capsys.readouterr().err.strip()
    assert err.startswith("error: ") and "\n" not in err and "4 ideas" in err and "has 1" in err and "--force" in err
    assert published_ideas(home) == 4
    assert cli.main(["ledger", "--force"]) == 0
    assert published_ideas(home) == 1


def test_app_out_writes_the_page_there_and_does_not_open_a_browser(home, tmp_path, monkeypatch, capsys):
    import webbrowser
    monkeypatch.setattr(webbrowser, "open", lambda *a, **k: pytest.fail("a browser was opened"))
    lab = Lab()
    _fill(lab.db, 2)
    lab.db.close()
    target = tmp_path / "elsewhere" / "page.html"
    assert cli.main(["app", "--out", str(target)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["page"] == str(target) and out["opened_in_browser"] is False and out["ideas"] == 2
    assert target.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert not (tmp_path / "data" / "app" / "ideas.html").exists()     # the default page is untouched


def test_app_published_builds_from_the_published_file_and_leaves_the_users_ledger_alone(home, tmp_path):
    published = tmp_path / "published.jsonl"
    src = ExperimentDB(tmp_path / "src.sqlite")
    _fill(src, 3)
    src.export_jsonl(published)
    src.close()
    target = tmp_path / "site" / "index.html"
    assert ideas_app.build_published(target, published) == {"page": str(target), "ideas": 3}
    html = target.read_text(encoding="utf-8")
    payload = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1))
    assert [i["title"] for i in payload["ideas"]] == [f"Made-up idea {i}" for i in range(3)]
    assert not (tmp_path / "data").exists()                            # no database or page in the user's data folder


def test_app_published_needs_out(home, capsys):
    assert cli.main(["app", "--published"]) == 1
    assert "--out" in capsys.readouterr().err
