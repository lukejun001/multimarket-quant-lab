"""Ledger -> Turso mirror, tested offline against a fake /v2/pipeline backed by an in-memory sqlite database."""
from __future__ import annotations

import base64
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
import requests

from mqlab import ledger_sync as ls
from mqlab.experiments.db import ExperimentDB

TOKEN = "SECRET-TOKEN-abc123"
URL = "https://example-db.turso.io"


def _enc(v: Any) -> dict[str, Any]:
    if v is None:
        return {"type": "null"}
    if isinstance(v, int):
        return {"type": "integer", "value": str(v)}
    if isinstance(v, float):
        return {"type": "float", "value": v}
    if isinstance(v, bytes):
        return {"type": "blob", "base64": base64.b64encode(v).decode()}
    return {"type": "text", "value": v}


def _dec(d: dict[str, Any]) -> Any:
    t = d["type"]
    return {"null": lambda: None, "integer": lambda: int(d["value"]), "float": lambda: d["value"],
            "text": lambda: d["value"], "blob": lambda: base64.b64decode(d["base64"])}[t]()


class _Resp:
    def __init__(self, status: int, body: Any = None, text: str = ""):
        self.status_code, self._body, self.text, self.headers = status, body, text or json.dumps(body), {}

    def json(self) -> Any:
        return self._body


class FakeTurso:
    """Implements POST /v2/pipeline over sqlite3 :memory:, plus failure injection and request logging."""

    def __init__(self) -> None:
        self.db = sqlite3.connect(":memory:", isolation_level=None)
        self.posts: list[dict[str, Any]] = []
        self.urls: list[str] = []
        self.headers_seen: list[dict[str, str]] = []
        self.fail_on_post: set[int] = set()       # 1-based post numbers that raise a network error
        self.force_status: int | None = None
        self.force_body: str = ""
        self.api_error: str | None = None

    def reset_remote(self) -> None:
        self.db.close()
        self.db = sqlite3.connect(":memory:", isolation_level=None)

    def row_statements(self, since: int = 0) -> int:
        n = 0
        for body in self.posts[since:]:
            for r in body["requests"]:
                if r["type"] == "execute" and r["stmt"]["sql"].lstrip().upper().startswith(("INSERT", "DELETE")):
                    n += 1
        return n

    def post(self, url: str, json: Any = None, headers: Any = None, timeout: Any = None) -> _Resp:   # noqa: A002
        self.posts.append(json)
        self.urls.append(url)
        self.headers_seen.append(dict(headers or {}))
        if len(self.posts) in self.fail_on_post:
            raise requests.ConnectionError(f"boom talking to host with {headers}")
        if self.force_status is not None:
            return _Resp(self.force_status, text=self.force_body)
        results: list[dict[str, Any]] = []
        for r in json["requests"]:
            if r["type"] == "close":
                results.append({"type": "ok", "response": {"type": "close"}})
                continue
            st = r["stmt"]
            try:
                if self.api_error and st["sql"].lstrip().upper().startswith("INSERT"):
                    raise sqlite3.Error(self.api_error)
                cur = self.db.execute(st["sql"], [_dec(a) for a in st.get("args", [])])
                rows = [[_enc(c) for c in row] for row in cur.fetchall()]
                results.append({"type": "ok", "response": {"type": "execute", "result": {
                    "cols": [{"name": d[0]} for d in (cur.description or [])], "rows": rows, "affected_row_count": max(cur.rowcount, 0)}}})
            except sqlite3.Error as exc:
                results.append({"type": "error", "error": {"message": str(exc), "code": "SQLITE_ERROR"}})
        return _Resp(200, {"baton": None, "base_url": None, "results": results})

    def table(self, name: str) -> list[tuple]:
        return self.db.execute(f'SELECT * FROM "{name}" ORDER BY 1').fetchall()


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(ls, "load_env", lambda: None)
    monkeypatch.setenv(ls.ENV_URL, URL)
    monkeypatch.setenv(ls.ENV_TOKEN, TOKEN)


@pytest.fixture
def fake() -> FakeTurso:
    return FakeTurso()


@pytest.fixture
def paths(tmp_path):
    return tmp_path / "ledger.sqlite", tmp_path / "state.sqlite"


def _seed(path: Path, n_hyp: int = 4, n_exp: int = 6) -> None:
    db = ExperimentDB(path)
    for i in range(n_hyp):
        hid, _ = db.add_hypothesis(source="template", family="f", market_type="crypto", title=f"h{i}", rationale="r" * 50, spec={"i": i})
        for j in range(n_exp):
            db.add_experiment(hid, engine="e", fidelity="x", strategy="s", params={"j": j}, instruments=["A"], interval="1d", start="a", end="b",
                              status="ok", metrics_full={"sharpe": 0.1 * j, "blob": "z" * 500}, n_trades=j)
        db.add_verdict(hid, "negative", "nope", deflated_sharpe=None if i % 2 else 0.3)
    db.close()


def _local_tables(path: Path) -> dict[str, list[tuple]]:
    conn = sqlite3.connect(path)
    names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    out = {n: conn.execute(f'SELECT * FROM "{n}" ORDER BY 1').fetchall() for n in names}
    conn.close()
    return out


def _run(fake: FakeTurso, paths, **kw) -> dict[str, Any]:
    kw.setdefault("sleep", lambda s: None)
    return ls.sync(paths[0], paths[1], session=fake, **kw)


def _assert_equal(fake: FakeTurso, paths) -> None:
    for name, rows in _local_tables(paths[0]).items():
        assert fake.table(name) == rows, name


def _state_count(paths) -> int:
    conn = sqlite3.connect(paths[1])
    try:
        return conn.execute("SELECT count(*) FROM synced").fetchone()[0]
    finally:
        conn.close()


def _local_exec(path: Path, sql: str, args: tuple = ()) -> None:
    conn = sqlite3.connect(path)
    conn.execute(sql, args)
    conn.commit()
    conn.close()


# ---- behaviour ------------------------------------------------------------------------------------------------
def test_first_sync_equals_local_and_second_sends_no_rows(fake, paths):
    _seed(paths[0])
    res = _run(fake, paths)
    assert res["ok"] and res["row_statements"] > 0
    _assert_equal(fake, paths)
    assert {r[1] for r in fake.db.execute("SELECT type, name FROM sqlite_master")} >= {"experiments_by_hypothesis", "paper_marks"}
    mark = len(fake.posts)
    res2 = _run(fake, paths)
    assert res2["ok"] and res2["row_statements"] == 0 and fake.row_statements(mark) == 0
    assert all(t["upserted"] == 0 and t["deleted"] == 0 for t in res2["tables"].values())


def test_update_insert_delete_propagate(fake, paths):
    _seed(paths[0])
    _run(fake, paths)
    _local_exec(paths[0], "UPDATE hypotheses SET title = 'changed' WHERE id = 1")
    _local_exec(paths[0], "DELETE FROM experiments WHERE id = 2")
    _local_exec(paths[0], "DELETE FROM verdicts WHERE id = 1")
    _local_exec(paths[0], "INSERT INTO deployments (hypothesis_id, created_at, account, capital, config) VALUES (1,'t','acct',100.0,'{}')")
    res = _run(fake, paths)
    assert res["ok"]
    assert res["tables"]["hypotheses"]["upserted"] == 1 and res["tables"]["experiments"]["deleted"] == 1
    assert res["tables"]["deployments"]["upserted"] == 1
    _assert_equal(fake, paths)


def test_added_local_column_propagates(fake, paths):
    _seed(paths[0])
    _run(fake, paths)
    _local_exec(paths[0], "ALTER TABLE verdicts ADD COLUMN extra TEXT NOT NULL DEFAULT 'x'")
    _local_exec(paths[0], "UPDATE verdicts SET extra = 'v' || id")
    res = _run(fake, paths)
    assert res["ok"]
    assert "extra" in [r[1] for r in fake.db.execute("PRAGMA table_info(verdicts)")]
    _assert_equal(fake, paths)


def test_remote_recreated_empty_triggers_resend(fake, paths):
    _seed(paths[0])
    _run(fake, paths)
    fake.reset_remote()
    res = _run(fake, paths)
    assert res["ok"] and res["row_statements"] > 0
    _assert_equal(fake, paths)


def test_remote_extra_rows_are_deleted(fake, paths):
    _seed(paths[0])
    _run(fake, paths)
    fake.db.execute("INSERT INTO verdicts (id, hypothesis_id, created_at, verdict, reason) VALUES (999, 1, 't', 'negative', 'stray')")
    res = _run(fake, paths)
    assert res["ok"] and res["tables"]["verdicts"]["deleted"] == 1
    _assert_equal(fake, paths)


def test_a_different_small_ledger_cannot_empty_the_mirror(fake, paths, tmp_path):
    _seed(paths[0], n_hyp=6, n_exp=10)                      # 60 experiments mirrored
    _run(fake, paths)
    before = fake.table("experiments")
    other = tmp_path / "other.sqlite"                       # some other ledger: a test's, or a fresh data folder's
    _seed(other, n_hyp=1, n_exp=2)
    for state in (paths[1], tmp_path / "fresh_state.sqlite"):    # with the old sync state and with none at all
        with pytest.raises(ls.LedgerSyncError, match="refusing to delete"):
            ls.sync(other, state, session=fake, sleep=lambda s: None)
        assert fake.table("experiments") == before
    res = ls.sync(other, paths[1], session=fake, sleep=lambda s: None, allow_mass_delete=True)
    assert res["ok"] and len(fake.table("experiments")) == 2


def test_full_resends_everything(fake, paths):
    _seed(paths[0])
    first = _run(fake, paths)
    res = _run(fake, paths, full=True)
    assert res["ok"] and res["row_statements"] == first["row_statements"]


def test_mid_sync_failure_then_retry(fake, paths):
    _seed(paths[0])
    fake.fail_on_post = {6}
    with pytest.raises(ls.LedgerSyncError):
        _run(fake, paths, max_rows=5, retries=0)
    acked = sum(len(fake.table(t)) for t in ("hypotheses", "experiments", "verdicts"))
    assert 0 < _state_count(paths) == acked < sum(len(r) for r in _local_tables(paths[0]).values())   # nothing marked early
    res = _run(fake, paths, max_rows=5)
    assert res["ok"]
    _assert_equal(fake, paths)


def test_transient_failure_is_retried(fake, paths):
    _seed(paths[0])
    fake.fail_on_post = {2}
    sleeps: list[float] = []
    res = _run(fake, paths, sleep=sleeps.append)
    assert res["ok"] and sleeps == [1.0]
    _assert_equal(fake, paths)


def test_oversized_row_goes_alone_and_bytes_chunking(fake, paths):
    _seed(paths[0], n_hyp=1, n_exp=3)
    _local_exec(paths[0], "UPDATE experiments SET meta = ? WHERE id = 2", ("q" * 50_000,))
    res = _run(fake, paths, max_bytes=10_000)
    assert res["ok"]
    _assert_equal(fake, paths)
    sizes = [[r for r in b["requests"] if r["type"] == "execute" and r["stmt"]["sql"].startswith("INSERT INTO \"experiments\"")] for b in fake.posts]
    sizes = [s for s in sizes if s]
    assert any(len(s) == 1 and len(json.dumps(s[0])) > 50_000 for s in sizes)
    assert len(sizes) >= 3                                   # 3 experiments, byte limit forces separate requests


def test_row_count_chunking(fake, paths):
    _seed(paths[0])
    res = _run(fake, paths, max_rows=3)
    assert res["ok"]
    for b in fake.posts:
        assert sum(1 for r in b["requests"] if r["type"] == "execute" and r["stmt"]["sql"].startswith(("INSERT", "DELETE"))) <= 3
    assert res["requests"] > 5


def test_value_round_trip(fake, paths):
    conn = sqlite3.connect(paths[0])
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, n, i, f, s, b)")
    rows = [(1, None, 2**62, 1.5, "héllo ☃ 'q' \"d\"", b"\x00\xffbytes"),
            (2, None, -(2**63), -0.0, "", b""),
            (3, None, 9007199254740993, 1e308, "x", b"\x01"),
            (4, None, 0, 5e-324, "multi\nline", b"z")]
    conn.executemany("INSERT INTO t VALUES (?,?,?,?,?,?)", rows)
    conn.execute("INSERT INTO t VALUES (5, ?, 1, ?, 'nan-as-null', NULL)", (None, float("nan")))
    conn.commit()
    conn.close()
    assert _run(fake, paths)["ok"]
    assert fake.table("t") == _local_tables(paths[0])["t"]
    assert fake.table("t")[2][2] == 9007199254740993


def test_encoder_edge_cases():
    assert ls.encode_value(float("nan")) == {"type": "null"}
    assert ls.encode_value(float("inf"))["value"] == 1.7976931348623157e308
    assert ls.encode_value(float("-inf"))["value"] == -1.7976931348623157e308
    assert ls.encode_value(2**70) == {"type": "integer", "value": str(2**70)}
    assert ls.encode_value(True) == {"type": "integer", "value": "1"}
    json.dumps(ls.encode_value(float("inf")), allow_nan=False)


@pytest.mark.parametrize("raw", ["libsql://example-db.turso.io", "https://example-db.turso.io/", "example-db.turso.io",
                                 "libsql://example-db.turso.io?authToken=zzz"])
def test_url_normalised(fake, paths, raw):
    _seed(paths[0], 1, 1)
    assert _run(fake, paths, url=raw)["ok"]
    assert set(fake.urls) == {"https://example-db.turso.io/v2/pipeline"}
    assert all(h == {"Authorization": f"Bearer {TOKEN}"} for h in fake.headers_seen)


@pytest.mark.parametrize("missing", [ls.ENV_URL, ls.ENV_TOKEN])
def test_not_configured_skips(monkeypatch, fake, paths, missing):
    monkeypatch.delenv(missing)
    assert ls.configured() is False
    assert ls.sync(paths[0], paths[1], session=fake) == {"skipped": "not configured"}
    assert fake.posts == []


def test_configured_true():
    assert ls.configured() is True


# ---- token hygiene, never-raise, read-only ----------------------------------------------------------------------
def _leak_free(paths, fake, *things: Any, capsys=None) -> None:
    for t in things:
        assert TOKEN not in str(t) and TOKEN not in repr(t)
    assert TOKEN.encode() not in paths[1].read_bytes()
    assert all(TOKEN not in u for u in fake.urls)
    if capsys is not None:
        out = capsys.readouterr()
        assert TOKEN not in out.out and TOKEN not in out.err


def test_token_never_leaks(fake, paths, capsys):
    _seed(paths[0], 1, 2)
    fake.force_status, fake.force_body = 401, f'{{"error":"bad token {TOKEN}"}}'
    with pytest.raises(ls.LedgerSyncError) as e1:
        _run(fake, paths)
    assert "401" in str(e1.value)
    fake.force_status = None
    n = len(fake.posts)
    fake.fail_on_post = {n + 1, n + 2, n + 3, n + 4}
    with pytest.raises(ls.LedgerSyncError) as e2:
        _run(fake, paths, retries=3)
    assert "network error" in str(e2.value)
    fake.fail_on_post = set()
    fake.api_error = f"constraint failed for {TOKEN}"
    with pytest.raises(ls.LedgerSyncError) as e3:
        _run(fake, paths)
    assert "constraint failed" in str(e3.value)
    quiet = [ls.sync_quietly(db_path=paths[0], state_path=paths[1], session=fake, sleep=lambda s: None)]
    fake.api_error = None
    ok = _run(fake, paths)
    ls._print_summary(ok)
    _leak_free(paths, fake, e1.value, e2.value, e3.value, quiet, ok, capsys=capsys)


def test_sync_quietly_never_raises(fake, paths):
    _seed(paths[0], 1, 1)
    fake.fail_on_post = {1, 2, 3, 4}
    res = ls.sync_quietly(db_path=paths[0], state_path=paths[1], session=fake, retries=1, sleep=lambda s: None)
    assert res["ok"] is False and isinstance(res["error"], str) and len(res["error"]) < 400
    res = ls.sync_quietly(db_path=paths[0].parent / "missing.sqlite", state_path=paths[1], session=fake)
    assert res["ok"] is False and "not found" in res["error"]
    bad = paths[0].parent / "junk.sqlite"
    bad.write_bytes(b"not a database" * 100)
    assert ls.sync_quietly(db_path=bad, state_path=paths[1], session=fake)["ok"] is False
    assert ls.sync_quietly(db_path=paths[0], state_path=paths[1], session=object())["ok"] is False   # even a broken transport


def test_ledger_file_untouched(fake, paths):
    _seed(paths[0])
    before = (paths[0].read_bytes(), paths[0].stat().st_mtime_ns)
    _run(fake, paths)
    _run(fake, paths, full=True)
    ls.status(paths[0], paths[1], session=fake)
    assert (paths[0].read_bytes(), paths[0].stat().st_mtime_ns) == before
    assert sorted(p.name for p in paths[0].parent.iterdir()) == ["ledger.sqlite", "state.sqlite"]


def test_status_and_main(fake, paths, monkeypatch, capsys):
    _seed(paths[0])
    st = ls.status(paths[0], paths[1], session=fake)
    assert st["configured"] and st["local"]["hypotheses"] == 4 and st["remote"]["hypotheses"] is None and st["last_sync"] is None
    mark = len(fake.posts)
    _run(fake, paths)
    st = ls.status(paths[0], paths[1], session=fake)
    assert st["remote"] == st["local"] and st["last_sync"]
    assert fake.row_statements(mark) > 0 and fake.row_statements(len(fake.posts) - 1) == 0
    monkeypatch.setattr(ls, "data_dir", lambda: paths[0].parent)
    (paths[0].parent / "experiments.sqlite").write_bytes(paths[0].read_bytes())
    monkeypatch.delenv(ls.ENV_TOKEN)
    assert ls.main([]) == 0 and "skipped" in capsys.readouterr().out
