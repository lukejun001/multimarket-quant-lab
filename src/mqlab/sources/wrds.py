"""WRDS (Wharton Research Data Services) PostgreSQL access, built so the account cannot be locked or leaked.

Rules this module enforces:
- The password is typed only by the human, in their own terminal, into `login()`. It goes to exactly one place: the
  libpq password file (`pgpass_path()`). It is never an argument, never printed, logged, put in an exception or in the
  failure marker / access report (messages are scrubbed against the stored password). `connect()` has no password
  parameter at all: libpq reads the pgpass file itself.
- Every connection may trigger a Duo push on the owner's phone; ten unanswered or denied pushes lock the Duo account and
  many rapid connections can get the IP banned. So: one connection per command, NO automatic retry, and nothing here
  is meant for scheduled jobs. After a failed connect a marker (`data/wrds_connect_failure.json`) blocks further
  connects for 15 minutes unless `force=True`. A successful connect removes it.
- WRDS data is licensed: it must stay private. `data/` is git-ignored, everything else in the repo is publishable, so
  `fetch_to_parquet` refuses (before connecting) any destination that does not resolve inside `data/`.
- Which tables the account may read is unknown until a first connection: `check()` writes a metadata-only report
  (no data rows) to `data/wrds_access.json`.

The driver is imported lazily through `_driver()` (psycopg2 is optional; tests inject a fake).
"""
from __future__ import annotations

import argparse
import datetime as dt
import getpass
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from mqlab import paths

HOST = "wrds-pgdata.wharton.upenn.edu"
PORT = 9737
DBNAME = "wrds"
APPLICATION_NAME = "research-client"
CONNECT_TIMEOUT_S = 60                          # leaves time to approve the Duo push
BLOCK_SECONDS = 15 * 60
LOGIN_COMMAND = "python -m mqlab wrds login"
MARKER_NAME = "wrds_connect_failure.json"
REPORT_NAME = "wrds_access.json"

#: tables whose existence, readability and columns `check()` reports. Extend freely.
WANTED_TABLES: tuple[str, ...] = (
    "crsp.dsf_v2", "crsp.msf_v2", "crsp.stksecurityinfohist", "crsp.stkdelists", "crsp.stkdistributions",
    "crsp.stocknames_v2", "crsp.dsf", "crsp.msf", "crsp.dsi", "crsp.dsenames", "crsp.dsedelist", "crsp.dsp500list",
    "crsp.dsp500list_v2", "crsp_a_indexes.dsp500list_v2", "crsp_m_indexes.msp500list_v2", "crsp.ccmxpf_lnkhist",
    "comp.funda", "comp.fundq", "comp.sec_shortint", "ff.factors_daily", "tr_ibes.statsum_epsus", "tr_13f.s34",
    "optionm_all.secprd",
)
DAILY_TABLES = ("crsp.dsf_v2", "crsp.dsf")
DATE_COLUMNS = ("dlycaldt", "date")

LIBRARIES_SQL = (
    "select nspname from pg_namespace where has_schema_privilege(nspname, 'USAGE') and nspname !~ '^pg_' "
    "and nspname !~ '_old$' and nspname !~ '_new$' and nspname <> 'information_schema' order by 1"
)
_IDENT = re.compile(r"^[a-z0-9_]+\.[a-z0-9_]+$")


class WrdsError(RuntimeError):
    pass


class WrdsNotConfigured(WrdsError):
    pass


class WrdsConnectBlocked(WrdsError):
    pass


class WrdsConnectError(WrdsError):
    pass


def _driver() -> Any:
    """The PostgreSQL driver module (test seam)."""
    try:
        import psycopg2
    except ImportError as exc:
        raise WrdsError("psycopg2 is not installed: run  pip install psycopg2-binary") from exc
    return psycopg2


def _now() -> float:
    return time.time()


# ---------------------------------------------------------------- pgpass

def pgpass_path() -> Path:
    if os.environ.get("PGPASSFILE"):
        return Path(os.environ["PGPASSFILE"])
    if os.name == "nt":
        appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(appdata) / "postgresql" / "pgpass.conf"
    return Path.home() / ".pgpass"


def _escape(field: str) -> str:
    return field.replace("\\", "\\\\").replace(":", "\\:")


def _split_line(line: str) -> list[str]:
    fields, cur, i = [], [], 0
    while i < len(line):
        c = line[i]
        if c == "\\" and i + 1 < len(line):
            cur.append(line[i + 1])
            i += 2
            continue
        if c == ":":
            fields.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    fields.append("".join(cur))
    return fields


def _is_wrds(fields: list[str]) -> bool:
    return len(fields) >= 5 and fields[0] == HOST and fields[1] == str(PORT) and fields[2] == DBNAME


def _wrds_entries() -> list[list[str]]:
    p = pgpass_path()
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            f = _split_line(line)
            if _is_wrds(f):
                out.append(f)
    return out


def _write_pgpass_line(user: str, password: str) -> Path:
    """Replace (or add) the WRDS line, keeping every other line untouched."""
    p = pgpass_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    kept: list[str] = []
    if p.is_file():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip() and not line.lstrip().startswith("#") and _is_wrds(_split_line(line)):
                continue
            kept.append(line)
    kept.append(":".join(_escape(x) for x in (HOST, str(PORT), DBNAME, user, password)))
    tmp = p.with_name(p.name + ".tmp")
    _write_private(tmp, "\n".join(kept) + "\n")
    os.replace(tmp, p)
    return p


def _write_private(path: Path, text: str, posix: bool | None = None) -> None:
    """Write a file only its owner can read. On POSIX it is created with mode 0600 (os.open with O_EXCL, after removing
    any leftover), so it is never readable by others, not even between creation and a later chmod. On Windows the
    per-user profile folder it lives in is what keeps it private, as before."""
    if not (os.name != "nt" if posix is None else posix):
        path.write_text(text, encoding="utf-8")
        return
    path.unlink(missing_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def username() -> str | None:
    """`WRDS_USERNAME` from the environment, else the user in the WRDS line of the pgpass file."""
    env = os.environ.get("WRDS_USERNAME")
    if env:
        return env
    entries = _wrds_entries()
    return entries[-1][3] if entries else None


def configured() -> bool:
    u = username()
    return bool(u) and any(e[3] == u for e in _wrds_entries())


def _scrub(text: str) -> str:
    """Remove any stored WRDS password from text destined for output, markers or reports."""
    for e in _wrds_entries():
        if e[4]:
            text = text.replace(e[4], "***")
    return text


# ---------------------------------------------------------------- connection

def _marker_path() -> Path:
    return paths.data_dir() / MARKER_NAME


def last_failure() -> dict | None:
    p = _marker_path()
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"ts": _now(), "time": "unknown", "error_class": "UnreadableMarker", "message": ""}


def connect(force: bool = False, statement_timeout_s: int = 300) -> Any:
    """One psycopg2 connection (autocommit). No password argument, no retry; see the module docstring."""
    if not configured():
        raise WrdsNotConfigured(f"No WRDS credentials found in {pgpass_path()}. The account owner must run, in their "
                                f"own terminal:  {LOGIN_COMMAND}")
    fail = last_failure()
    if fail and not force:
        wait = BLOCK_SECONDS - (_now() - float(fail.get("ts", 0)))
        if wait > 0:
            raise WrdsConnectBlocked(
                f"Last WRDS connect failed at {fail.get('time')} ({fail.get('error_class')}). Refusing to connect for "
                f"another {int(wait // 60) + 1} min: repeated attempts can lock the Duo account (10 unanswered pushes) "
                "or get the IP banned. Fix the cause first, then pass force=True (CLI: --force) if you must.")
    try:
        conn = _driver().connect(
            host=HOST, port=PORT, dbname=DBNAME, user=username(), sslmode="require",
            connect_timeout=CONNECT_TIMEOUT_S, application_name=APPLICATION_NAME,
            options=f"-c statement_timeout={int(statement_timeout_s) * 1000}")
    except WrdsError:
        raise
    except Exception as exc:
        msg = _scrub(str(exc)).strip().splitlines()[0][:300] if str(exc).strip() else ""
        cls = type(exc).__name__
        _marker_path().parent.mkdir(parents=True, exist_ok=True)
        _marker_path().write_text(json.dumps(
            {"ts": _now(), "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
             "error_class": cls, "message": msg}), encoding="utf-8")
        raise WrdsConnectError(f"WRDS connection failed ({cls}): {msg}. Not retrying; further connects are blocked "
                               "for 15 minutes.") from None
    try:
        conn.autocommit = True
    except Exception:
        pass
    try:    # read `numeric` columns straight into floats (prices, returns): far faster than Decimal objects for millions of rows
        ext = _driver().extensions
        ext.register_type(ext.new_type(ext.DECIMAL.values, "NUMERIC_AS_FLOAT", lambda v, cur: None if v is None else float(v)), conn)
    except Exception:
        pass
    _marker_path().unlink(missing_ok=True)
    return conn


class _Conn:
    """Use the given connection, or open one for the block and close it afterwards."""

    def __init__(self, conn: Any = None, **kw: Any) -> None:
        self.given, self.kw, self.conn = conn, kw, conn

    def __enter__(self) -> Any:
        if self.conn is None:
            self.conn = connect(**self.kw)
        return self.conn

    def __exit__(self, *exc: Any) -> None:
        if self.given is None and self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass


def _one(conn: Any, sql: str, params: Any = None) -> list[tuple]:
    cur = conn.cursor()
    try:
        cur.execute(sql, params) if params is not None else cur.execute(sql)
        return list(cur.fetchall())
    finally:
        cur.close()


# ---------------------------------------------------------------- login

def login(input_fn: Callable[[str], str] = input, getpass_fn: Callable[[str], str] = getpass.getpass,
          out: Callable[[str], Any] = print, require_tty: bool = True, force: bool = False) -> int:
    if require_tty and not sys.stdin.isatty():
        out("wrds login must be run by the account owner in their own interactive terminal (it asks for the WRDS "
            f"password, which nobody else may see or type). Open a terminal and run:  {LOGIN_COMMAND}")
        return 2
    try:
        user = input_fn("WRDS username: ").strip()
        password = getpass_fn("WRDS password (typing is hidden): ")
    except EOFError:    # no keyboard behind stdin (Windows reports the null device as a terminal)
        out(f"\nNothing can be typed here. Open your own terminal and run:  {LOGIN_COMMAND}")
        return 2
    if not user or not password:
        out("Username and password are both required; nothing was written.")
        return 1
    p = _write_pgpass_line(user, password)
    out(f"Saved the WRDS line in {p} (the only place the password is stored).")
    out("Now making ONE test connection. Approve the Duo push on your phone when it arrives (waiting up to "
        f"{CONNECT_TIMEOUT_S} s). If it is not approved the connection will not be retried automatically.")
    try:
        conn = connect(force=force)
    except WrdsError as exc:
        out(f"Login not confirmed: {_scrub(str(exc))}")
        return 1
    try:
        n = len(_one(conn, LIBRARIES_SQL))
    except Exception as exc:
        out(f"Connected, but listing libraries failed ({type(exc).__name__}).")
        return 1
    finally:
        try:
            conn.close()
        except Exception:
            pass
    out(f"Connection works. The account can see {n} data libraries. Next: python -m mqlab wrds check")
    return 0


# ---------------------------------------------------------------- check

def _quote(name: str) -> str:
    if not _IDENT.match(name):
        raise ValueError(f"bad table name {name!r}")
    return ".".join(f'"{x}"' for x in name.split("."))


def _err(exc: Exception) -> str:
    return f"{type(exc).__name__}: {_scrub(str(exc)).strip().splitlines()[0][:200] if str(exc).strip() else ''}"


def _guard(conn: Any) -> None:
    try:
        conn.rollback()
    except Exception:
        pass


def check(conn: Any = None) -> dict:
    """Metadata-only access report (libraries, wanted tables, columns, CRSP daily date range) on ONE connection."""
    with _Conn(conn) as c:
        report: dict[str, Any] = {
            "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "host": HOST, "libraries": sorted(r[0] for r in _one(c, LIBRARIES_SQL)), "tables": {}, "date_range": None}
        for t in WANTED_TABLES:
            schema, name = t.split(".")
            info: dict[str, Any] = {"exists": False, "selectable": False, "columns": []}
            try:
                info["exists"] = bool(_one(c, "select to_regclass(%s) is not null", (f'"{schema}"."{name}"',))[0][0])
            except Exception as exc:
                _guard(c)
                info["error"] = _err(exc)
            try:
                info["columns"] = [{"name": r[0], "type": r[1]} for r in _one(
                    c, "select column_name, data_type from information_schema.columns "
                       "where table_schema = %s and table_name = %s order by ordinal_position", (schema, name))]
                info["exists"] = info["exists"] or bool(info["columns"])
            except Exception as exc:
                _guard(c)
                info.setdefault("error", _err(exc))
            if info["exists"]:
                try:
                    _one(c, f"select 1 from {_quote(t)} limit 1")
                    info["selectable"] = True
                except Exception as exc:
                    _guard(c)
                    info["error"] = _err(exc)
            report["tables"][t] = info
        for t in DAILY_TABLES:
            info = report["tables"][t]
            col = next((x for x in DATE_COLUMNS if any(k["name"] == x for k in info["columns"])), None)
            if not (info["selectable"] and col):
                continue
            try:
                _one(c, "select set_config('statement_timeout', %s, false)", ("120000",))
                lo, hi = _one(c, f'select min("{col}"), max("{col}") from {_quote(t)}')[0]
                report["date_range"] = {"table": t, "column": col, "min": str(lo), "max": str(hi)}
            except Exception as exc:
                _guard(c)
                report["date_range"] = {"table": t, "column": col, "error": _err(exc)}
            break
    (paths.data_dir() / REPORT_NAME).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def render(report: dict) -> str:
    lines = [f"WRDS access report ({report.get('checked_at')})",
             f"{len(report['libraries'])} libraries: {', '.join(report['libraries'])}", ""]
    for t, i in report["tables"].items():
        state = "readable" if i["selectable"] else ("exists, NOT readable" if i["exists"] else "missing")
        extra = f"  [{len(i['columns'])} columns]" if i["columns"] else ""
        lines.append(f"  {t:<34} {state}{extra}")
    dr = report.get("date_range")
    if dr:
        lines += ["", f"{dr['table']}.{dr['column']}: " + (dr["error"] if "error" in dr else f"{dr['min']} .. {dr['max']}")]
    lines += ["", f"Full report (columns and types): {paths.data_dir() / REPORT_NAME}"]
    return "\n".join(lines)


# ---------------------------------------------------------------- fetching

def _inside_data(dest: Path) -> Path:
    root = paths.data_dir().resolve()
    d = Path(dest).resolve()
    if d == root or root not in d.parents:
        raise WrdsError(f"WRDS data may only be written inside {root} (git-ignored, private); refusing {d}")
    return d


#: PostgreSQL type number -> the Arrow type its column is stored as. The type is fixed per column before the first row is
#: written, from what the server says the column is, so a column that is empty in the first chunk, or whose numbers
#: gain digits later, cannot change type halfway through a file. `numeric` becomes a float (prices, returns, factors).
_PG_ARROW = {16: "bool", 20: "int64", 21: "int64", 23: "int64", 26: "int64", 700: "float64", 701: "float64", 1700: "float64",
             1082: "date32", 1114: "timestamp", 1184: "timestamptz", 18: "string", 19: "string", 25: "string", 1042: "string", 1043: "string"}


def _arrow_schema(description: Any, first_rows: list) -> Any:
    import decimal

    import pyarrow as pa

    made = {"bool": pa.bool_(), "int64": pa.int64(), "float64": pa.float64(), "date32": pa.date32(), "string": pa.string(),
            "timestamp": pa.timestamp("us"), "timestamptz": pa.timestamp("us", tz="UTC")}
    fields = []
    for i, column in enumerate(description):
        known = _PG_ARROW.get(column[1] if len(column) > 1 else None)
        if known:
            kind = made[known]
        else:    # a type this table does not list: take it from the first rows; text when they say nothing
            values = [r[i] for r in first_rows]
            kind = pa.float64() if any(isinstance(v, decimal.Decimal) for v in values) else pa.array(values).type
            kind = pa.string() if pa.types.is_null(kind) else kind
        fields.append(pa.field(str(column[0]), kind))
    return pa.schema(fields)


def _fit(value: Any, kind: Any) -> Any:
    import pyarrow as pa

    if value is None:
        return None
    if pa.types.is_floating(kind):
        return float(value)
    if pa.types.is_string(kind) and not isinstance(value, str):
        return str(value)
    return value


def fetch_to_parquet(sql: str, params: tuple | dict | None, dest: Path, chunk_rows: int = 200_000,
                     conn: Any = None) -> dict:
    """Stream a query to one Parquet file with a server-side cursor (bounded memory); dest must be inside data/."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    d = _inside_data(dest)
    d.parent.mkdir(parents=True, exist_ok=True)
    tmp = d.with_name(d.name + ".part")
    t0, rows, writer = time.time(), 0, None
    try:
        with _Conn(conn) as c:
            # A server-side cursor lives inside a transaction. (One declared WITH HOLD outside a transaction would make
            # the shared server copy the whole result aside before the first row arrives.)
            was_autocommit = bool(getattr(c, "autocommit", False))
            if was_autocommit:
                c.autocommit = False
            cur = c.cursor(name="mqlab_fetch")
            try:
                cur.itersize = chunk_rows
                cur.execute(sql, params)
                schema = None
                while True:
                    batch = cur.fetchmany(chunk_rows)
                    if schema is None:
                        if cur.description is None:
                            raise WrdsError("query returned no result set")
                        schema = _arrow_schema(cur.description, batch)
                    if not batch and writer is not None:
                        break
                    table = pa.Table.from_arrays(
                        [pa.array([_fit(r[i], f.type) for r in batch], type=f.type) for i, f in enumerate(schema)], schema=schema)
                    if writer is None:
                        writer = pq.ParquetWriter(str(tmp), schema)
                    writer.write_table(table)
                    rows += len(batch)
                    if not batch:
                        break
            finally:
                for end in (cur.close, c.rollback):    # reading only: nothing to keep
                    try:
                        end()
                    except Exception:
                        pass
                if was_autocommit:
                    c.autocommit = True
        writer.close()
        writer = None
        os.replace(tmp, d)
    except BaseException:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        tmp.unlink(missing_ok=True)
        raise
    return {"rows": rows, "bytes": d.stat().st_size, "seconds": round(time.time() - t0, 2), "path": str(d)}


def query(sql: str, params: tuple | dict | None = None, conn: Any = None, max_rows: int = 1_000_000) -> pd.DataFrame:
    """Small results as a DataFrame; raises rather than pulling more than max_rows rows."""
    with _Conn(conn) as c:
        cur = c.cursor()
        try:
            cur.execute(sql, params)
            rows = cur.fetchmany(max_rows + 1)
            if len(rows) > max_rows:
                raise WrdsError(f"query returns more than {max_rows} rows: use fetch_to_parquet")
            return pd.DataFrame(rows, columns=[x[0] for x in cur.description])
        finally:
            cur.close()


# ---------------------------------------------------------------- CLI

def status() -> dict:
    rep = paths.data_dir() / REPORT_NAME
    checked = None
    if rep.is_file():
        try:
            checked = json.loads(rep.read_text(encoding="utf-8")).get("checked_at")
        except (OSError, ValueError):
            pass
    return {"configured": configured(), "username_present": username() is not None, "pgpass": str(pgpass_path()),
            "last_failure": last_failure(), "last_check": checked}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mqlab wrds", description="WRDS access (one connection per command, no retries).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("login", "check"):
        sp = sub.add_parser(name)
        sp.add_argument("--force", action="store_true", help="connect even inside the 15-minute block after a failure")
    sub.add_parser("status", help="show configuration and last failure (no connection)")
    args = ap.parse_args(argv)
    if args.cmd == "login":
        return login(force=args.force)
    if args.cmd == "status":
        s = status()
        print(f"configured: {s['configured']}  username present: {s['username_present']}  pgpass: {s['pgpass']}")
        f = s["last_failure"]
        print("last connect failure: " + (f"{f.get('time')} {f.get('error_class')}: {f.get('message')}" if f else "none"))
        print(f"last check: {s['last_check'] or 'never'}")
        return 0
    try:
        conn = connect(force=args.force)
        try:
            print(render(check(conn)))
        finally:
            conn.close()
        return 0
    except WrdsError as exc:
        print(_scrub(str(exc)))
        return 1
    except Exception as exc:
        print(f"check failed: {_err(exc)}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
