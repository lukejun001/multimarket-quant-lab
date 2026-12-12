"""Offline tests for mqlab.sources.wrds: a fake psycopg2 driver, a temp pgpass file and a temp data dir. No network."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from mqlab.sources import wrds

PW = "s3cr:et\\pw!Z9"


class FakeCursor:
    def __init__(self, conn, name=None):
        self.conn, self.name, self.itersize, self.closed = conn, name, None, False
        self.description, self._rows, self._pos = None, [], 0

    def execute(self, sql, params=None):
        self.conn.executed.append((sql, params))
        cols, rows = self.conn.handler(sql, params)
        self.description = [(c,) for c in cols]
        self._rows, self._pos = rows, 0

    def fetchall(self):
        return list(self._rows)

    def fetchmany(self, n):
        self.conn.fetches += 1
        if self.conn.fail_on_fetch and self.conn.fetches >= self.conn.fail_on_fetch:
            raise RuntimeError("boom mid-stream")
        out = self._rows[self._pos:self._pos + n]
        self._pos += n
        return out

    def close(self):
        self.closed = True


class FakeConn:
    def __init__(self, handler):
        self.handler, self.executed, self.fetches, self.fail_on_fetch = handler, [], 0, 0
        self.autocommit, self.closed, self.cursor_kwargs = False, False, []

    def cursor(self, **kw):
        self.cursor_kwargs.append(kw)
        return FakeCursor(self, kw.get("name"))

    def rollback(self):
        pass

    def close(self):
        self.closed = True


class FakeDriver:
    def __init__(self, handler=None, fail: Exception | None = None):
        self.handler, self.fail, self.calls, self.conns = handler or (lambda s, p: (["x"], [])), fail, [], []

    def connect(self, **kw):
        self.calls.append(kw)
        if self.fail:
            raise self.fail
        conn = FakeConn(self.handler)
        self.conns.append(conn)
        return conn


def check_handler(sql, params):
    if "pg_namespace" in sql:
        return ["nspname"], [("comp",), ("crsp",)]
    if "to_regclass" in sql:
        return ["x"], [(params[0] in ('"crsp"."dsf_v2"', '"crsp"."msf_v2"', '"crsp"."dsf"'),)]
    if "information_schema.columns" in sql:
        if tuple(params) in (("crsp", "dsf_v2"), ("crsp", "msf_v2")):
            return ["column_name", "data_type"], [("permno", "integer"), ("dlycaldt", "date")]
        if tuple(params) == ("crsp", "dsf"):
            return ["column_name", "data_type"], [("date", "date")]
        return ["column_name", "data_type"], []
    if sql.startswith("select 1 from"):
        if '"msf_v2"' in sql:
            raise RuntimeError("permission denied for table msf_v2")
        return ["x"], [(1,)]
    if "min(" in sql:
        return ["min", "max"], [(pd.Timestamp("1925-12-31").date(), pd.Timestamp("2024-12-31").date())]
    return ["x"], []


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setenv("MQLAB_DATA_DIR", str(data))
    monkeypatch.setenv("PGPASSFILE", str(tmp_path / "pg" / "pgpass"))
    monkeypatch.delenv("WRDS_USERNAME", raising=False)
    return tmp_path


def use_driver(monkeypatch, driver):
    monkeypatch.setattr(wrds, "_driver", lambda: driver)
    return driver


def do_login(**kw):
    lines: list[str] = []
    rc = wrds.login(input_fn=lambda _: "alice", getpass_fn=lambda _: PW, out=lines.append, require_tty=False, **kw)
    return rc, lines


def all_text(root: Path) -> str:
    return "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in root.rglob("*") if p.is_file()
                     and p.name != "pgpass")


# ---------------------------------------------------------------- pgpass

def test_pgpass_path_env_and_appdata(monkeypatch, tmp_path):
    monkeypatch.setenv("PGPASSFILE", str(tmp_path / "x"))
    assert wrds.pgpass_path() == tmp_path / "x"
    monkeypatch.delenv("PGPASSFILE")
    if os.name != "nt":                      # pathlib cannot make Windows paths on another system: the APPDATA rule is Windows-only
        assert wrds.pgpass_path() == Path.home() / ".pgpass"
        return
    monkeypatch.setenv("APPDATA", str(tmp_path / "ad"))
    monkeypatch.setattr(wrds.os, "name", "nt")
    assert wrds.pgpass_path() == tmp_path / "ad" / "postgresql" / "pgpass.conf"


def test_write_creates_replaces_preserves_and_escapes(env):
    p = wrds.pgpass_path()
    wrds._write_pgpass_line("alice", PW)
    assert p.read_text().splitlines() == [r"wrds-pgdata.wharton.upenn.edu:9737:wrds:alice:s3cr\:et\\pw!Z9"]
    p.write_text("# keep\nother.host:5432:db:u:pw\n" + p.read_text(), encoding="utf-8")
    wrds._write_pgpass_line("bob", "new")
    lines = p.read_text().splitlines()
    assert lines[:2] == ["# keep", "other.host:5432:db:u:pw"]
    assert lines[2:] == ["wrds-pgdata.wharton.upenn.edu:9737:wrds:bob:new"]
    assert wrds._split_line("a\\:b\\\\c:d") == ["a:b\\c", "d"]
    wrds._write_pgpass_line("alice", PW)
    assert wrds._wrds_entries()[0][3:] == ["alice", PW]


def test_username_from_file_and_env(env, monkeypatch):
    assert wrds.username() is None and not wrds.configured()
    wrds._write_pgpass_line("alice", PW)
    assert wrds.username() == "alice" and wrds.configured()
    monkeypatch.setenv("WRDS_USERNAME", "carol")
    assert wrds.username() == "carol" and not wrds.configured()    # no pgpass line for that user


# ---------------------------------------------------------------- login

def test_login_refuses_without_terminal(env, monkeypatch):
    class NoTty:
        def isatty(self):
            return False
    monkeypatch.setattr(wrds.sys, "stdin", NoTty())
    use_driver(monkeypatch, driver := FakeDriver())
    lines: list[str] = []
    assert wrds.login(input_fn=lambda _: pytest.fail("asked"), getpass_fn=lambda _: pytest.fail("asked"),
                      out=lines.append) == 2
    assert "own" in lines[0] and not driver.calls and not wrds.pgpass_path().exists()


def test_login_success_counts_libraries_and_never_emits_password(env, monkeypatch, capsys):
    driver = use_driver(monkeypatch, FakeDriver(check_handler))
    rc, lines = do_login()
    assert rc == 0 and len(driver.calls) == 1
    assert any("2 data libraries" in x for x in lines) and any("Duo" in x for x in lines)
    assert wrds._wrds_entries()[0][4] == PW
    rep = wrds.check(driver.connect())
    err = capsys.readouterr()
    blob = "\n".join(lines) + err.out + err.err + json.dumps(rep) + all_text(env)
    assert PW not in blob and "s3:et" not in blob
    assert "password" not in json.dumps(driver.calls).lower()


def test_login_failure_never_leaks_password(env, monkeypatch):
    use_driver(monkeypatch, FakeDriver(fail=RuntimeError(f"auth failed for alice with {PW}")))
    rc, lines = do_login()
    assert rc == 1
    assert PW not in "\n".join(lines) + all_text(env)


# ---------------------------------------------------------------- connect

def test_connect_params_have_no_password(env, monkeypatch):
    wrds._write_pgpass_line("alice", PW)
    driver = use_driver(monkeypatch, FakeDriver())
    conn = wrds.connect()
    kw = driver.calls[0]
    assert (kw["host"], kw["port"], kw["dbname"], kw["user"]) == (wrds.HOST, 9737, "wrds", "alice")
    assert kw["sslmode"] == "require" and kw["connect_timeout"] == 60 and "password" not in kw
    assert "statement_timeout=300000" in kw["options"] and PW not in json.dumps(kw)
    assert conn.autocommit is True


def test_connect_not_configured(env, monkeypatch):
    driver = use_driver(monkeypatch, FakeDriver())
    with pytest.raises(wrds.WrdsNotConfigured, match="wrds login"):
        wrds.connect()
    assert not driver.calls


def test_failed_connect_marks_blocks_then_force_and_success_clear(env, monkeypatch):
    wrds._write_pgpass_line("alice", PW)
    clock = [1000.0]
    monkeypatch.setattr(wrds, "_now", lambda: clock[0])
    driver = use_driver(monkeypatch, FakeDriver(fail=RuntimeError(f"timeout; pw {PW}")))
    with pytest.raises(wrds.WrdsConnectError):
        wrds.connect()
    marker = wrds._marker_path()
    assert marker.is_file() and PW not in marker.read_text() and "RuntimeError" in marker.read_text()
    with pytest.raises(wrds.WrdsConnectBlocked, match="Duo"):
        wrds.connect()
    assert len(driver.calls) == 1                                   # the blocked call never reached the driver
    clock[0] += 16 * 60                                             # block expires by itself
    with pytest.raises(wrds.WrdsConnectError):
        wrds.connect()
    assert len(driver.calls) == 2
    driver.fail = None
    with pytest.raises(wrds.WrdsConnectBlocked):
        wrds.connect()
    wrds.connect(force=True)
    assert len(driver.calls) == 3 and not marker.exists()
    wrds.connect()                                                  # cleared: allowed again


# ---------------------------------------------------------------- check

def test_check_tolerates_one_failing_table_and_writes_json(env, monkeypatch):
    wrds._write_pgpass_line("alice", PW)
    driver = use_driver(monkeypatch, FakeDriver(check_handler))
    rep = wrds.check()
    assert len(driver.calls) == 1 and driver.conns[0].closed
    assert rep["libraries"] == ["comp", "crsp"]
    assert set(rep["tables"]) == set(wrds.WANTED_TABLES)
    t = rep["tables"]
    assert t["crsp.dsf_v2"]["exists"] and t["crsp.dsf_v2"]["selectable"]
    assert t["crsp.dsf_v2"]["columns"][1] == {"name": "dlycaldt", "type": "date"}
    assert t["crsp.msf_v2"]["exists"] and not t["crsp.msf_v2"]["selectable"] and "permission denied" in t["crsp.msf_v2"]["error"]
    assert t["crsp.dsf"]["selectable"]                              # the table after the failing one is still reported
    assert not t["comp.funda"]["exists"]
    assert rep["date_range"] == {"table": "crsp.dsf_v2", "column": "dlycaldt", "min": "1925-12-31", "max": "2024-12-31"}
    saved = json.loads((env / "data" / "wrds_access.json").read_text())
    assert saved["tables"]["crsp.dsf"]["selectable"] and PW not in json.dumps(saved)
    assert "crsp.dsf_v2" in wrds.render(rep)


def test_check_date_range_failure_tolerated(env, monkeypatch):
    def handler(sql, params):
        if "min(" in sql:
            raise RuntimeError("canceling statement due to statement timeout")
        return check_handler(sql, params)
    rep = wrds.check(FakeConn(handler))
    assert "error" in rep["date_range"] and rep["tables"]["crsp.dsf"]["selectable"]


# ---------------------------------------------------------------- fetch / query

def rows_handler(n):
    return lambda sql, params: (["permno", "ret"], [(i, i / 10) for i in range(n)])


def test_fetch_refuses_outside_data_before_connecting(env, monkeypatch):
    wrds._write_pgpass_line("alice", PW)
    driver = use_driver(monkeypatch, FakeDriver())
    for bad in (env / "elsewhere" / "x.parquet", env / "data" / ".." / "x.parquet", env / "data"):
        with pytest.raises(wrds.WrdsError, match="inside"):
            wrds.fetch_to_parquet("select 1", None, bad)
    assert not driver.calls


def test_fetch_streams_chunks_into_one_parquet(env):
    conn = FakeConn(rows_handler(25))
    dest = env / "data" / "wrds" / "t.parquet"
    res = wrds.fetch_to_parquet("select * from t where a = %s", (1,), dest, chunk_rows=10, conn=conn)
    assert res["rows"] == 25 and res["bytes"] > 0 and "seconds" in res
    assert conn.fetches >= 3 and conn.cursor_kwargs[0]["name"]
    df = pd.read_parquet(dest)
    assert len(df) == 25 and list(df.columns) == ["permno", "ret"] and df["permno"].iloc[-1] == 24
    assert not list(dest.parent.glob("*.part"))


def test_fetch_error_leaves_no_partial_file(env):
    conn = FakeConn(rows_handler(25))
    conn.fail_on_fetch = 2
    dest = env / "data" / "t.parquet"
    with pytest.raises(RuntimeError, match="boom"):
        wrds.fetch_to_parquet("select 1", None, dest, chunk_rows=10, conn=conn)
    assert not dest.exists() and not list(dest.parent.glob("*"))


def test_fetch_empty_result(env):
    dest = env / "data" / "e.parquet"
    assert wrds.fetch_to_parquet("select 1", None, dest, conn=FakeConn(rows_handler(0)))["rows"] == 0
    assert len(pd.read_parquet(dest)) == 0


def test_query_and_max_rows_guard(env):
    df = wrds.query("select 1", conn=FakeConn(rows_handler(5)), max_rows=5)
    assert len(df) == 5 and list(df.columns) == ["permno", "ret"]
    with pytest.raises(wrds.WrdsError, match="more than 4 rows"):
        wrds.query("select 1", conn=FakeConn(rows_handler(5)), max_rows=4)


# ---------------------------------------------------------------- CLI

def test_main_status_makes_no_connection(env, monkeypatch, capsys):
    driver = use_driver(monkeypatch, FakeDriver())
    assert wrds.main(["status"]) == 0
    assert "configured: False" in capsys.readouterr().out
    assert not driver.calls


def test_main_check_exit_codes(env, monkeypatch, capsys):
    driver = use_driver(monkeypatch, FakeDriver(check_handler))
    assert wrds.main(["check"]) == 1                                # not configured
    assert not driver.calls
    wrds._write_pgpass_line("alice", PW)
    assert wrds.main(["check"]) == 0 and "crsp.dsf_v2" in capsys.readouterr().out
    driver.fail = RuntimeError("down")
    assert wrds.main(["check"]) == 1
    assert wrds.main(["check"]) == 1 and len(driver.calls) == 2     # second call blocked, no new connection
    assert wrds.main(["status"]) == 0 and "RuntimeError" in capsys.readouterr().out


def test_main_login_without_terminal_returns_2(env, monkeypatch):
    class NoTty:
        def isatty(self):
            return False
    monkeypatch.setattr(wrds.sys, "stdin", NoTty())
    assert wrds.main(["login"]) == 2
