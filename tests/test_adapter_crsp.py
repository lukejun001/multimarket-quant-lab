"""The CRSP stock universe, on a SYNTHETIC raw set (made-up permnos 90001.., made-up prices) built in a temporary data
directory. Offline: nothing here reads the licensed files or touches WRDS, and nothing is written outside the temporary directory."""
from __future__ import annotations

import datetime as dt
import json
import re

import numpy as np
import pandas as pd
import pytest

from mqlab import Lab, adapters, paths, registry
from mqlab.adapters._us_equity import us_stock_cost_model
from tests.conftest import assert_canonical_bars
from mqlab.adapters import _index_members
from mqlab.adapters.crsp import Crsp
from mqlab.costs import CostModel
from mqlab.sources import crsp_cache, wrds
from mqlab.types import DataKind, Instrument, MarketType, validate_frame

DAYS = pd.bdate_range("2000-11-01", periods=300)
ALIAS_DAY = "2001-06-29"                     # stands in for 2015-12-31, which these made-up bars do not reach
# permno: (first day index, rows, exchange, half-spread in bps)
PLAN = {90001: (0, 300, "N", 10.0), 90002: (0, 200, "N", 0.1), 90003: (0, 150, "N", 800.0), 90004: (0, 100, "N", 20.0),
        90005: (0, 300, "Q", 30.0), 90006: (100, 150, "N", 40.0)}
EXPECTED_LAST = {90002: -0.9999, 90003: -0.30, 90004: 0.0, 90006: -0.12}       # the delisting-day return the build must use
PRICE0 = {90001: 50.0, 90002: 20.0, 90003: 8.0, 90004: 33.0, 90005: 12.0, 90006: 70.0}
GAP = (50, 51)                                                            # 90005 has no return on these rows


def _date(ts: pd.Timestamp) -> dt.date:
    return ts.date()


def make_raw(mutate_tail: float | None = None) -> dict[str, pd.DataFrame]:
    """The five raw tables. `mutate_tail`: half-spread in bps to put on the last 12 quotes of permno 90001 (a look-ahead probe)."""
    rng = np.random.default_rng(11)
    rows = []
    for permno, (first, count, exch, bps) in PLAN.items():
        true = rng.normal(0.0004, 0.012, count)
        price = PRICE0[permno] * np.cumprod(1.0 + true)
        ret, prc = true.copy(), price.copy()
        if permno == 90005:
            ret[list(GAP)], prc[list(GAP)] = np.nan, np.nan
            ret[GAP[1] + 1] = price[GAP[1] + 1] / price[GAP[0] - 1] - 1.0      # the next return spans the gap, as CRSP's does
            prc[10] = -price[10]                                              # a bid/ask midpoint price is stored negative
        h = np.full(count, bps / 1e4)
        bid, ask = price * (1 - h), price * (1 + h)
        if permno == 90001 and mutate_tail is not None:
            bid[-12:], ask[-12:] = price[-12:] * (1 - mutate_tail / 1e4), price[-12:] * (1 + mutate_tail / 1e4)
        bid[list(GAP) if permno == 90005 else []] = np.nan
        ask[list(GAP) if permno == 90005 else []] = np.nan
        if permno == 90006:
            bid[:10], ask[:10] = np.nan, np.nan                                # no quotes yet: the cross-section stands in
        opn, high, low = price * 1.002, price * 1.01, price * 0.99
        if permno == 90001:
            opn[30], high[30], low[30] = np.nan, price[30] * 0.95, price[30] * 1.05      # a row whose high/low do not bound the close
        flag = np.array([""] * count, dtype=object)
        vol = np.full(count, 1_000_000.0)
        if permno in EXPECTED_LAST:
            flag[-1] = "Y"
            ret[-1], prc[-1] = np.nan, np.nan
            for a in (bid, ask, opn, high, low):
                a[-1] = np.nan
            vol[-1] = 0.0
            if permno == 90002:
                ret[-1] = -1.0                                                # a delisting return of -100 %
        rows.append(pd.DataFrame({
            "permno": permno, "dlycaldt": [_date(d) for d in DAYS[first:first + count]], "dlyprc": prc, "dlyprcflg": "TR", "dlyopen": opn, "dlyhigh": high,
            "dlylow": low, "dlyvol": vol, "dlyret": ret, "dlybid": bid, "dlyask": ask, "dlydelflg": flag, "primaryexch": exch}))
    ghost = rows[0].iloc[:40].assign(permno=90098)
    daily = pd.concat([*rows, ghost], ignore_index=True)
    d = lambda s: dt.date.fromisoformat(s)  # noqa: E731
    members = pd.DataFrame({
        "permno": [90001, 90002, 90003, 90004, 90005, 90006, 90098, 90097], "indno": 1000500, "indfam": 1100500, "mbrflg": "NORM",
        "mbrstartdt": [d("1990-01-01")] * 6 + [d("1996-06-01"), d("1990-01-01")],
        "mbrenddt": [d("2025-12-31")] * 7 + [d("1995-06-30")]})
    delists = pd.DataFrame({
        "permno": [90002, 90003, 90004, 90006], "delistingdt": [_date(DAYS[199]), _date(DAYS[149]), _date(DAYS[99]), _date(DAYS[249])],
        "deldtprc": np.nan, "delactiontype": ["GDR", "GDR", "MER", "GDR"], "delstatustype": ["VCL", "VCL", "FPAY", "VCL"],
        "delreasontype": ["BKPY", "BKPY", "UNAV", "FING"], "delpaymenttype": ["PRCF", "PRCF", "STK", "PRCF"], "delpermno": [90002, 90003, 90004, 90006],
        "delret": [-1.0, np.nan, np.nan, -0.12], "delretmisstype": ["NA", "DG", "MV", "NA"]})
    names = pd.DataFrame({
        "permno": [90001, 90001, 90002, 90003, 90004, 90005, 90006], "namedt": [d("1990-01-01"), d("2001-01-01"), d("1990-01-01"), d("1990-01-01"),
                                                                                  d("1990-01-01"), d("1990-01-01"), d("1990-01-01")],
        "nameenddt": [d("2000-12-31"), d("2025-12-31")] + [d("2025-12-31")] * 5, "ticker": ["OLD", "TKA", "TKE", "TKD", "TKC", "BRK", "TKB"],
        "issuernm": "MADE UP CO", "primaryexch": "N"})
    return {"sp500_members": members, "sp500_names": names, "sp500_delists": delists, "sp500_daily": daily,
            "ff_factors_daily": pd.DataFrame({"date": [d("2000-11-01")], "mktrf": [0.0], "smb": [0.0], "hml": [0.0], "rf": [0.0], "umd": [0.0]})}


def write_raw(root, tables: dict[str, pd.DataFrame]) -> None:
    folder = root / "cache" / "wrds"
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_parquet(folder / f"{name}.parquet")


def expected_returns(permno: int) -> pd.Series:
    """The fixture's own returns on its raw rows, with the delisting return and the clipping the build is specified to apply."""
    raw = make_raw()["sp500_daily"]
    rows = raw[raw["permno"] == permno]
    ret = rows["dlyret"].to_numpy(dtype=float).copy()
    if permno in EXPECTED_LAST:
        ret[-1] = EXPECTED_LAST[permno]
    return pd.Series(np.maximum(np.nan_to_num(ret, nan=0.0), -0.9999), index=pd.DatetimeIndex(pd.to_datetime(rows["dlycaldt"])).tz_localize("UTC"))


#: The adapter legitimately rewrites this file whenever a real process fetches a stitched tail (the lab's schedule, another
#: terminal), so it cannot be part of a before/after comparison; `no_real_state_writes` below checks that no TEST writes it.
_LIVE_STATE = {"stitch_state.json", "stitch_state.json.part"}


def real_files() -> dict[str, int]:
    root = paths.REPO_ROOT / "data"
    return {str(p): p.stat().st_mtime_ns for sub in ("crsp", "cache/wrds") for p in (root / sub).glob("*") if p.is_file() and p.name not in _LIVE_STATE}


@pytest.fixture(autouse=True)
def no_real_state_writes(monkeypatch):
    """Every test: the adapter's state file must resolve to a temporary data directory, never to the repository's data/ (a test that
    forgot to point MQLAB_DATA_DIR at a temporary directory would otherwise write the real one, which real_files cannot see)."""
    from mqlab.adapters import crsp as adapter
    original = adapter._state_path

    def checked():
        path = original()
        assert paths.REPO_ROOT / "data" not in path.resolve().parents, f"a test would write the real state file {path}"
        return path
    monkeypatch.setattr(adapter, "_state_path", checked)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("crsp_data")
    mp = pytest.MonkeyPatch()
    mp.setenv("MQLAB_DATA_DIR", str(root))
    before = real_files()
    write_raw(root, make_raw())
    mp.setattr(crsp_cache, "ALIAS_DATE", ALIAS_DAY)
    mp.setattr(_index_members, "UNIVERSE_2015", ("TKA@2015", "TKB@2015", "TKC@2015", "TKD@2015", "BRK.B@2015", "NOPE@2015"))
    summary = crsp_cache.build()
    yield {"root": root, "summary": summary}
    mp.undo()
    assert real_files() == before, "a test touched the real data/ files"


@pytest.fixture
def bars(built):
    return pd.read_parquet(crsp_cache.bars_path())


def per_permno(bars, permno):
    return bars[bars["permno"] == permno].reset_index(drop=True)


# ---------------------------------------------------------------- building

def test_members_on_picks_by_date(built):
    assert crsp_cache.members_on("1995-12-31") == [90001, 90002, 90003, 90004, 90005, 90006]       # 90098 joins in 1996, 90097 left in 1995
    assert 90098 in crsp_cache.members_on("1996-06-01") and 90097 in crsp_cache.members_on("1995-06-30") and 90097 not in crsp_cache.members_on("1995-07-01")
    assert crsp_cache.members_on("1980-01-01") == []


def test_the_summary_counts_each_treatment_of_a_missing_return(built):
    s = built["summary"]
    assert s["permnos"] == 6 and s["permnos_ending_before_last_date"] == 4 and s["permnos_with_delisting_row"] == 4
    assert s["delisting_return_from_delisting_table"] == 1 and s["delisting_return_for_cause_minus_30pct"] == 1
    assert s["delisting_return_zero_merged_or_unknown"] == 1
    assert s["rows_dropped_no_return"] == 2 and s["rows_returns_clipped"] == 1
    assert s["permnos_anchored_before_last_bar"] == 4 and s["last_date"] == DAYS[299].strftime("%Y-%m-%d") and s["first_date"] == DAYS[0].strftime("%Y-%m-%d")
    assert s["aliases"] == 2 and set(s["median_half_spread_bps_by_year"]) == {"2000"}
    meta = json.loads(crsp_cache.members_path().read_text(encoding="utf-8"))
    assert meta["permnos"] == [90001, 90002, 90003, 90004, 90005, 90006] and meta["instruments"]["90002"]["delisted"] and not meta["instruments"]["90001"]["delisted"]
    assert meta["instruments"]["90006"]["first"] == DAYS[100].strftime("%Y-%m-%d") and meta["instruments"]["90006"]["last"] == DAYS[249].strftime("%Y-%m-%d")
    assert 90098 not in meta["permnos"] and 90097 not in meta["permnos"]


def test_compounding_the_bars_reproduces_the_returns_including_the_delisting_day(bars):
    for permno in PLAN:
        got = per_permno(bars, permno)
        close = pd.Series(got["close"].to_numpy(), index=pd.DatetimeIndex(got["date"]).tz_localize("UTC"))
        expected = expected_returns(permno)
        index = (1.0 + expected).cumprod().reindex(close.index)       # null-return days carry 0; a later return spans the gap
        np.testing.assert_allclose(close.pct_change().iloc[1:], index.pct_change().iloc[1:], atol=1e-9, rtol=0)
        np.testing.assert_allclose(close.iloc[-1] / close.iloc[0], index.iloc[-1] / index.iloc[0], rtol=1e-9)
    gap_days = {pd.Timestamp(DAYS[i]) for i in GAP}
    assert not gap_days & set(per_permno(bars, 90005)["date"]) and len(per_permno(bars, 90005)) == 298     # no return, no bar
    assert len(per_permno(bars, 90002)) == 200 and len(per_permno(bars, 90006)) == 150                       # the delisting rows are kept


def test_the_last_close_is_the_last_raw_price_or_the_last_traded_one_compounded(bars):
    raw = make_raw()["sp500_daily"]
    for permno in (90001, 90005):
        got = per_permno(bars, permno)
        last_price = abs(float(raw[raw["permno"] == permno]["dlyprc"].iloc[-1]))
        assert got["close"].iloc[-1] == pytest.approx(last_price, rel=1e-12) and got["close_raw"].iloc[-1] == pytest.approx(last_price, rel=1e-12)
    for permno, ret in EXPECTED_LAST.items():     # the delisting row has no price: anchored on the last traded bar, then the return applied
        got, rows = per_permno(bars, permno), raw[raw["permno"] == permno]
        before = float(rows["dlyprc"].iloc[-2])
        assert got["close"].iloc[-2] == pytest.approx(before, rel=1e-12)
        assert got["close"].iloc[-1] == pytest.approx(before * (1.0 + ret), rel=1e-9) and np.isnan(got["close_raw"].iloc[-1]) and got["volume"].iloc[-1] == 0.0
    assert got["delisted"].sum() == 1 and bool(got["delisted"].iloc[-1])
    assert not bars[bars["permno"].isin([90001, 90005])]["delisted"].any()
    assert bars[bars["delisted"]]["permno"].nunique() == 4


def test_prices_are_positive_and_ohlc_bound_the_close(bars):
    px = bars[["open", "high", "low", "close"]]
    assert np.isfinite(px.to_numpy()).all() and (px > 0).all().all()
    assert (bars["high"] >= bars[["open", "close"]].max(axis=1)).all() and (bars["low"] <= bars[["open", "close"]].min(axis=1)).all()
    row = per_permno(bars, 90001).iloc[30]                       # raw high below and low above the close: clamped around it
    assert row["high"] >= row["close"] >= row["low"] and row["open"] == pytest.approx(row["close"])
    ordinary = per_permno(bars, 90001).iloc[31]
    assert ordinary["high"] > ordinary["close"] > ordinary["low"]                                            # raw values are scaled, not replaced
    scale = ordinary["close"] / ordinary["close_raw"]
    raw = make_raw()["sp500_daily"]
    assert ordinary["high"] == pytest.approx(float(raw[raw["permno"] == 90001]["dlyhigh"].iloc[31]) * scale, rel=1e-12)
    assert (bars.groupby("permno")["date"].apply(lambda s: s.is_monotonic_increasing)).all() and bars["permno"].is_monotonic_increasing


def test_dollar_volume_is_the_real_dollar_volume(bars):
    have = bars[bars["close_raw"].notna()]
    np.testing.assert_allclose(have["volume"] * have["close"], have["volume_raw"] * have["close_raw"], rtol=1e-9)
    assert (bars["volume"] >= 0).all() and np.isfinite(bars["volume"]).all()


def test_gao_ritter_corrects_nasdaq_volume_by_date(bars):
    dates = np.array(["2000-12-29", "2001-01-31", "2001-02-01", "2001-12-31", "2002-01-02", "2003-12-31", "2004-01-02"], dtype="datetime64[ns]")
    np.testing.assert_allclose(crsp_cache.gao_ritter_divisor(dates, np.array(["Q"] * 7)), [2.0, 2.0, 1.8, 1.8, 1.6, 1.6, 1.0])
    np.testing.assert_allclose(crsp_cache.gao_ritter_divisor(dates, np.array(["N", "A", "X", "N", None, "N", "N"], dtype=object)), 1.0)
    q = per_permno(bars, 90005).set_index("date")["volume_raw"]
    assert q[pd.Timestamp("2000-12-29")] == pytest.approx(500_000.0) and q[pd.Timestamp("2001-01-31")] == pytest.approx(500_000.0)
    assert q[pd.Timestamp("2001-02-01")] == pytest.approx(1e6 / 1.8) and q[pd.Timestamp("2001-12-21")] == pytest.approx(1e6 / 1.8)
    assert per_permno(bars, 90001).set_index("date")["volume_raw"][pd.Timestamp("2000-12-29")] == pytest.approx(1e6)


def test_half_spread_is_backward_looking_clipped_and_falls_back_to_the_cross_section(bars):
    spread = lambda p: per_permno(bars, p)["half_spread_bps"].to_numpy()  # noqa: E731
    np.testing.assert_allclose(spread(90001), 10.0, rtol=1e-9)
    assert (spread(90002) == 0.5).all() and (spread(90003) == 500.0).all()                         # 0.1 bp and 800 bp, clipped
    np.testing.assert_allclose(spread(90005), 30.0, rtol=1e-9)                                     # the two quote-less days carry the last value forward
    late = spread(90006)
    np.testing.assert_allclose(late[:10], 20.0, rtol=1e-9)             # no quote yet: the median of the others' quotes that day
    np.testing.assert_allclose(late[10:], 40.0, rtol=1e-9)
    assert bars["half_spread_bps"].between(0.5, 500.0).all()


def test_a_later_quote_cannot_change_an_earlier_half_spread(built, monkeypatch, tmp_path):
    other = tmp_path / "other"
    monkeypatch.setenv("MQLAB_DATA_DIR", str(other))
    monkeypatch.setattr(_index_members, "UNIVERSE_2015", ())
    write_raw(other, make_raw(mutate_tail=400.0))
    crsp_cache.build()
    changed = per_permno(pd.read_parquet(crsp_cache.bars_path()), 90001)["half_spread_bps"].to_numpy()
    monkeypatch.setenv("MQLAB_DATA_DIR", str(built["root"]))
    baseline = per_permno(pd.read_parquet(crsp_cache.bars_path()), 90001)["half_spread_bps"].to_numpy()
    assert np.array_equal(changed[:-12], baseline[:-12]) and baseline[-1] == pytest.approx(10.0) and changed[-1] == pytest.approx(400.0)


def test_aliases_only_for_exact_ticker_matches_of_companies_still_trading(built):
    aliases = json.loads(crsp_cache.aliases_path().read_text(encoding="utf-8"))
    # TKA is permno 90001 by its name on the alias day (not its earlier one); TKB is 90006. TKC and TKD ended before; BRK != BRK.B
    assert aliases == {"90001": "TKA", "90006": "TKB"}


# ---------------------------------------------------------------- loading and the adapter

def test_the_loader_serves_a_frame_per_permno_and_caches_by_file(built):
    first = crsp_cache.load()
    assert crsp_cache.load() is first and first.permnos == [90001, 90002, 90003, 90004, 90005, 90006]
    frame = first.frame(90006)
    assert len(frame) == 150 and str(frame.index.tz) == "UTC" and frame.index.name == "ts" and list(frame.columns) == list(crsp_cache.BAR_COLUMNS)
    with pytest.raises(KeyError):
        first.frame(1)


def test_without_a_cache_the_adapter_is_blocked_and_nothing_else_breaks(monkeypatch, tmp_path):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path))
    a = adapters.get("crsp")
    ok, why = a.available()
    assert not ok and "python -m mqlab crsp build" in why
    assert a.replication_universes == {} and Crsp.replication_universes == {} and a.list_instruments() == []
    with pytest.raises(adapters.base.AdapterUnavailable):
        a.history("90001")
    assert any(e["adapter"] == "crsp" and e["status"] == "blocked" for e in registry._adapter_entries({}))
    assert not (tmp_path / "crsp").exists()


def test_the_adapter_declares_what_it_is(built):
    a = adapters.get("crsp")
    assert a.id == "crsp" and a.available() == (True, "") and Crsp.backtest_only is False and a.access == "paid" and a.research_universes == {}
    assert a.market_types[0].value == "equity" and a.intervals == ("1d",) and not a.quotable("90001") and not a.quotable("90002")
    text = a.limitations[a.market_types[0]].lower()
    for needle in ("borrow", "financing", "closing", "early nyse", "fees", "intraday", "2025-12-31"):
        assert needle in text
    inst = a.instrument("90001")
    assert inst.id == "crsp:90001" and inst.market_type.value == "equity"
    assert "MADE UP" not in json.dumps(inst.to_dict()) and "TKA" not in json.dumps(inst.to_dict())
    assert [i.id for i in a.list_instruments()] == [f"crsp:{p}" for p in (90001, 90002, 90003, 90004, 90005, 90006)]
    with pytest.raises(ValueError):
        a.instrument("TKA")


def test_history_is_canonical_served_from_memory_and_writes_no_files(built):
    a = adapters.get("crsp")
    df = a.history("90002")
    assert_canonical_bars(df, 200)
    assert validate_frame(df, DataKind.BARS) is not None and {"close_raw", "volume_raw"} <= set(df.columns) and len(df) == 200
    manifest = df.attrs["manifest"]
    assert manifest["rows"] == 200 and len(manifest["sha256"]) == 64 and manifest["adapter"] == "crsp" and manifest["cache"] == "memory"
    assert df.index[0] == pd.Timestamp(DAYS[0], tz="UTC")               # stamped 00:00 UTC of the trading date
    part = a.history("90001", start="2001-01-02", end="2001-03-01")      # start inclusive, end exclusive
    assert part.index[0] == pd.Timestamp("2001-01-02", tz="UTC") and part.index[-1] == pd.Timestamp("2001-02-28", tz="UTC")
    assert part.attrs["manifest"]["sha256"] != a.history("90001", start="2001-01-02", end="2001-03-02").attrs["manifest"]["sha256"]
    part["close"] = -1.0                                                  # a caller's edit cannot reach the cache
    assert (a.history("90001", start="2001-01-02", end="2001-03-01")["close"] > 0).all()
    assert not (built["root"] / "cache" / "crsp").exists()
    with pytest.raises(ValueError):
        a.history("90001", interval="1h")


def test_history_end_is_the_last_bar_of_companies_that_ended(built):
    a = adapters.get("crsp")
    assert a.history_end("90001") is None and a.history_end("90005") is None
    assert a.history_end("90002") == pd.Timestamp(DAYS[199], tz="UTC") and a.history_end("90006") == pd.Timestamp(DAYS[249], tz="UTC")
    assert a.history_end("90004").tzinfo is not None


def test_half_spreads_has_one_column_per_symbol_as_given_and_nan_without_a_bar(built):
    a = adapters.get("crsp")
    index = pd.DatetimeIndex(pd.bdate_range("2000-10-30", "2002-01-31", tz="UTC"), name="ts")
    out = a.half_spreads(["90006", "90001", "90002"], index)
    assert list(out.columns) == ["90006", "90001", "90002"] and out.index.equals(index) and out.shape == (len(index), 3)
    assert out["90006"].iloc[:2].isna().all() and out["90006"].notna().sum() == 150               # before its first bar
    assert out.loc[pd.Timestamp(DAYS[100], tz="UTC"), "90006"] == pytest.approx(20.0)
    assert out["90002"].loc[pd.Timestamp(DAYS[200], tz="UTC"):].isna().all() and out["90002"].notna().sum() == 200
    np.testing.assert_allclose(out["90001"].dropna(), 10.0, rtol=1e-9)
    assert a.half_spreads(["90001"], index[:0]).shape == (0, 1)


def test_the_cost_model_is_the_stock_model_with_the_companys_median_spread(built):
    a = adapters.get("crsp")
    m1, m3 = a.cost_model(a.instrument("90001")), a.cost_model("90003")
    assert m1.half_spread_bps == pytest.approx(10.0) and m3.half_spread_bps == 500.0 and a.cost_model(a.instrument("90002")).half_spread_bps == 0.5
    base = us_stock_cost_model(False)
    assert (m1.fee_per_unit, m1.fee_bps, m1.impact_coeff, m1.max_participation, m1.borrow_bps_annual, m1.financing_bps_annual) == \
           (base.fee_per_unit, base.fee_bps, base.impact_coeff, base.max_participation, base.borrow_bps_annual, base.financing_bps_annual)
    assert "closing quotes" in m1.notes.lower()


def test_replication_universes_list_the_snapshot(built):
    a = adapters.get("crsp")
    u = a.replication_universes["sp500_1995"]
    assert u["instruments"] == [f"crsp:{p}" for p in (90001, 90002, 90003, 90004, 90005, 90006)] and u["interval"] == "1d"
    assert (u["start"], u["end"]) == ("1996-01-01", "2026-01-01") and u["description"] and Crsp.replication_universes.keys() == {"sp500_1995"}


def test_a_backtest_holding_the_delisted_stock_ends_with_that_position_in_cash(built):
    lab = Lab(str(built["root"] / "lab.sqlite"))
    ids = ["crsp:90002", "crsp:90001"]
    free = CostModel(notes="frictionless")
    result = lab.backtest("buy_and_hold", ids, "2000-11-01", "2002-01-01", costs=free, liquidity=False, capital=1000.0, lag=1)
    a = adapters.get("crsp")
    closes = {i: a.history(i.split(":")[1])["close"] for i in ids}
    dead, live = closes["crsp:90002"], closes["crsp:90001"]
    t0, t_end = dead.index[1], dead.index[-1]                              # bought at the close of the second bar (lag 1), 50/50
    cash = 500.0 * dead[t_end] / dead[t0]                                   # the dead half is paid out at its last close ...
    expected = cash + 500.0 * live.iloc[-1] / live[t0]                      # ... and the live half keeps going
    assert result.equity.iloc[-1] == pytest.approx(expected, rel=1e-9)
    assert result.meta["positions_settled_at_series_end"] == 1 and result.weights["crsp:90002"].iloc[-1] == 0.0 and result.weights["crsp:90002"].loc[t_end] == 0.0
    assert result.weights["crsp:90001"].iloc[-1] > 0.0 and result.equity.loc[t_end] == pytest.approx(cash + 500.0 * live[t_end] / live[t0], rel=1e-9)
    assert dead[t_end] / dead.iloc[-2] - 1.0 == pytest.approx(-0.9999, abs=1e-9)           # what the holder lost on the delisting day


def test_a_backtest_with_costs_uses_the_dated_spread_per_bar(built):
    lab = Lab(str(built["root"] / "lab.sqlite"))
    inputs = lab.backtest_inputs(["crsp:90001", "crsp:90006"], "2000-11-01", "2002-01-01", "1d")
    assert inputs.spreads is not None and list(inputs.spreads.columns) == ["crsp:90001", "crsp:90006"]
    assert inputs.spreads["crsp:90006"].notna().sum() == 150 and inputs.prices["crsp:90006"].notna().sum() == 150
    assert inputs.spreads["crsp:90006"].iloc[100] == pytest.approx(20.0) and inputs.spreads["crsp:90006"].iloc[120] == pytest.approx(40.0)
    assert inputs.models["crsp:90001"].half_spread_bps == pytest.approx(10.0) and inputs.volumes is not None


# ---------------------------------------------------------------- command line and pulling

def test_pull_runs_the_five_recorded_queries_on_one_connection_and_the_cli_refuses_without_consent(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path))
    assert list(crsp_cache.PULL_JOBS) == ["sp500_members", "sp500_names", "sp500_delists", "ff_factors_daily", "sp500_daily"]
    assert all("1990-01-01" in crsp_cache.PULL_JOBS[k] for k in ("sp500_daily",)) and "crsp.dsf_v2" in crsp_cache.PULL_JOBS["sp500_daily"]
    monkeypatch.setattr(wrds, "connect", lambda *a, **k: pytest.fail("a connection was opened"))
    assert crsp_cache.main(["pull"]) == 2
    assert "--yes-connect" in capsys.readouterr().out
    seen = []
    monkeypatch.setattr(wrds, "fetch_to_parquet", lambda sql, params, dest, chunk_rows=0, conn=None: seen.append((sql, dest.name, conn)) or
                        {"rows": 1, "bytes": 1, "seconds": 0.0, "path": str(dest)})
    sentinel = object()
    out = crsp_cache.pull(conn=sentinel)
    assert [s[1] for s in seen] == [f"{k}.parquet" for k in crsp_cache.PULL_JOBS] and all(s[2] is sentinel for s in seen) and set(out) == set(crsp_cache.PULL_JOBS)
    assert all(s[0] == crsp_cache.PULL_JOBS[k] for s, k in zip(seen, crsp_cache.PULL_JOBS))


def test_status_and_build_commands_print_aggregates_only(built, capsys):
    assert crsp_cache.main(["status"]) == 0
    text = capsys.readouterr().out
    assert "bars_sp500_1995.parquet" in text and "present" in text and "permnos" in text
    assert "MADE UP" not in text and "TKA" not in text and "90001" not in text
    assert crsp_cache.main(["build"]) == 0
    assert '"permnos": 6' in capsys.readouterr().out


# ================================================================ the point-in-time universe (sp500_pit)
# A second synthetic raw set around the end of 2025, built in its own temporary data directory per test.
from mqlab.adapters import crsp as crsp_adapter       # noqa: E402

PIT_DAYS = pd.bdate_range("2025-09-01", "2025-12-31")
FIRST_MEMBER, FIRST_BAR = "2025-10-01", "2025-09-01"
SEAM = pd.Timestamp("2025-12-31", tz="UTC")
PIT_PRICE0 = {91001: 50.0, 91002: 20.0, 91003: 8.0, 91004: 33.0, 91005: 12.0, 91006: 70.0, 91007: 15.0, 91008: 40.0, 91009: 25.0, 91010: 18.0}
PIT_BPS = {91001: 10.0, 91002: 20.0, 91003: 30.0, 91004: 40.0, 91005: 50.0, 91006: 60.0, 91007: 70.0, 91008: 80.0, 91009: 35.0, 91010: 45.0}
PIT_SPELLS = {91001: [("2020-01-01", "2025-12-31")], 91002: [("2025-10-20", "2025-12-31")], 91003: [("2020-01-01", "2025-11-14")],
              91004: [("2020-01-01", "2025-11-21")], 91005: [("2020-01-01", "2025-10-15"), ("2025-11-03", "2025-12-31")],
              91006: [("2020-01-01", "2025-12-31")], 91007: [("2020-01-01", "2025-12-31")], 91008: [("2020-01-01", "2025-09-15")],
              91009: [("2020-01-01", "2025-11-07")],       # its delisting row is the very next row (2025-11-10): the grace bar
              91010: [("2020-01-01", "2025-11-05")]}       # its delisting row is three rows later: it just left the index
TICKER_ID = {"PAA": 1_091_001, "PAB": 1_091_002, "PAE": 2_091_005, "PAF": 1_091_006, "PAG": 1_091_007}       # 91005's open spell is its second
TICKER_2025 = {91001: "PAA", 91002: "PAB", 91005: "PAE", 91006: "PAF", 91007: "PAG"}
DELIST_ROWS = {91004: int(PIT_DAYS.get_loc(pd.Timestamp("2025-11-21"))), 91009: int(PIT_DAYS.get_loc(pd.Timestamp("2025-11-10"))),
               91010: int(PIT_DAYS.get_loc(pd.Timestamp("2025-11-10")))}           # last raw rows: delistings with table returns
DELIST_RET = {91004: -0.5, 91009: -0.2, 91010: -0.3}


def pit_id(permno: int, spell: int = 1) -> str:
    return str(permno + 1_000_000 * spell)


def make_pit_raw() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(5)
    rows = []
    for permno, price0 in PIT_PRICE0.items():
        count = DELIST_ROWS[permno] + 1 if permno in DELIST_ROWS else len(PIT_DAYS)
        true = rng.normal(0.0004, 0.012, count)
        price = price0 * np.cumprod(1.0 + true)
        ret, prc = true.copy(), price.copy()
        h = PIT_BPS[permno] / 1e4
        bid, ask = price * (1 - h), price * (1 + h)
        opn, high, low = price * 1.002, price * 1.01, price * 0.99
        flag = np.array([""] * count, dtype=object)
        vol = np.full(count, 1_000_000.0)
        if permno in DELIST_ROWS:
            flag[-1] = "Y"
            ret[-1], prc[-1], vol[-1] = np.nan, np.nan, 0.0
            for a in (bid, ask, opn, high, low):
                a[-1] = np.nan
        rows.append(pd.DataFrame({"permno": permno, "dlycaldt": [_date(d) for d in PIT_DAYS[:count]], "dlyprc": prc, "dlyprcflg": "TR", "dlyopen": opn,
                                  "dlyhigh": high, "dlylow": low, "dlyvol": vol, "dlyret": ret, "dlybid": bid, "dlyask": ask, "dlydelflg": flag, "primaryexch": "N"}))
    d = lambda s: dt.date.fromisoformat(s)  # noqa: E731
    spells = [(p, s, e) for p, sp in PIT_SPELLS.items() for s, e in sp]
    members = pd.DataFrame({"permno": [p for p, _, _ in spells], "indno": 1000500, "indfam": 1100500, "mbrflg": "NORM",
                            "mbrstartdt": [d(s) for _, s, _ in spells], "mbrenddt": [d(e) for _, _, e in spells]})
    dl = sorted(DELIST_ROWS)
    delists = pd.DataFrame({"permno": dl, "delistingdt": [_date(PIT_DAYS[DELIST_ROWS[p]]) for p in dl], "deldtprc": np.nan, "delactiontype": "GDR", "delstatustype": "VCL",
                            "delreasontype": "BKPY", "delpaymenttype": "PRCF", "delpermno": dl, "delret": [DELIST_RET[p] for p in dl], "delretmisstype": "NA"})
    # 91001: its 2015-day name is a ticker of the (patched) 2015 universe, its end-2025 name another; the others have one name
    names = pd.DataFrame({
        "permno": [91001, 91001, 91002, 91003, 91004, 91005, 91006, 91007, 91008],
        "namedt": [d("2020-01-01"), d("2025-11-15"), d("2020-01-01"), d("2020-01-01"), d("2020-01-01"), d("2020-01-01"), d("2020-01-01"), d("2020-01-01"), d("2020-01-01")],
        "nameenddt": [d("2025-11-14"), d("2025-12-31")] + [d("2025-12-31")] * 7,
        "ticker": ["OLDA", "PAA", "PAB", "ZZC", "ZZD", "PAE", "PAF", "PAG", "ZZH"], "issuernm": "MADE UP CO", "primaryexch": "N"})
    return {"sp500_members": members, "sp500_names": names, "sp500_delists": delists, "sp500_daily": pd.concat(rows, ignore_index=True),
            "ff_factors_daily": pd.DataFrame({"date": [d("2025-09-01")], "mktrf": [0.0], "smb": [0.0], "hml": [0.0], "rf": [0.0], "umd": [0.0]})}


PIT_ALIAS_DAY = "2025-11-10"          # stands in for 2015-12-31: 91001 is still called OLDA then


@pytest.fixture
def pit(tmp_path, monkeypatch):
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path))
    before = real_files()
    write_raw(tmp_path, make_pit_raw())
    monkeypatch.setattr(crsp_cache, "ALIAS_DATE", PIT_ALIAS_DAY)
    monkeypatch.setattr(_index_members, "UNIVERSE_2015", ("OLDA@2015", "PAE@2015", "NOPE@2015"))
    summary = crsp_cache.build_pit(FIRST_MEMBER, "2025-12-31", FIRST_BAR)
    a = adapters.get("crsp")
    a._stitches.clear(), a._latest.clear()
    yield {"root": tmp_path, "summary": summary, "bars": pd.read_parquet(crsp_cache.bars_path("sp500_pit")),
           "meta": json.loads(crsp_cache.members_path("sp500_pit").read_text(encoding="utf-8"))}
    a._stitches.clear(), a._latest.clear()
    assert real_files() == before, "a test touched the real data/ files"


class FakeAlpaca:
    """Stands in for the lab's alpaca adapter: a dated symbol's bars at its own price level (0.37 x CRSP's in December, so the
    stitch has something to rescale), 2026 returns of its own, and the hooks the crsp adapter calls. Records every request."""
    TAIL_DAYS = pd.bdate_range("2026-01-01", "2026-01-30", tz="UTC")
    K = 0.37

    def __init__(self) -> None:
        self.calls: list[tuple] = []                  # every history / quote request
        self.network: list[tuple] = []                # the history requests that were not answered from the fake's disk cache
        self._disk: dict[tuple, pd.DataFrame] = {}
        self.tail_days = self.TAIL_DAYS
        self.invalid: set[str] = set()
        self.empty: set[str] = set()
        self.raise_exc: dict[str, Exception] = {}
        self.ok = (True, "")
        self.raises: set[str] = set()
        self.mismatch: set[str] = set()
        self.skip_seam_day: set[str] = set()
        self.not_quotable: set[str] = set()
        self.ends: dict[str, pd.Timestamp] = {}
        self.half_spread = 3.3

    def available(self):
        return self.ok

    def history(self, symbol, kind="bars", start=None, end=None, interval="1d", refresh=False):
        """Like the real adapter's history: a disk cache keyed by (symbol, start, end) that `refresh` bypasses."""
        self.calls.append((symbol, start, end, refresh))
        key = (symbol, start, end)
        if not refresh and key in self._disk:
            return self._disk[key].copy()
        self.network.append(key)
        frame = self._fetch(symbol, start, end)
        self._disk[key] = frame
        return frame.copy()

    def _fetch(self, symbol, start, end):
        if symbol in self.raise_exc:
            raise self.raise_exc[symbol]
        if symbol in self.raises:
            raise RuntimeError("HTTP 429 slow down")
        if symbol in self.invalid:
            raise ValueError("bars: non-positive prices (set df.attrs['allow_nonpositive']=True for series that can go below zero)")
        permno = TICKER_ID[symbol.partition("@")[0]]
        crsp = crsp_cache.load("sp500_pit").frame(permno)
        if symbol in self.empty:
            return crsp.iloc[:0].copy()
        dec = crsp.loc[start:SEAM]
        rng = np.random.default_rng(permno)
        if symbol in self.mismatch:
            close_dec = 20.0 * np.cumprod(1.0 + rng.normal(0.0, 0.03, len(dec)))
        else:
            close_dec = dec["close"].to_numpy() * self.K
        tail_close = close_dec[-1] * np.cumprod(1.0 + rng.normal(0.001, 0.01, len(self.tail_days)))
        index = dec.index.append(self.tail_days).rename("ts")
        close = np.r_[close_dec, tail_close]
        frame = pd.DataFrame({"open": close * 0.999, "high": close * 1.01, "low": close * 0.99, "close": close,
                              "volume": 2_000_000.0 + np.arange(len(close)), "close_raw": close * 1.05}, index=index)
        if symbol in self.skip_seam_day:
            frame = frame.drop(SEAM)
        if symbol in self.ends:
            frame = frame[frame.index <= self.ends[symbol]]
        frame = frame[(frame.index >= start) & ((frame.index < end) if end is not None else True)]
        frame.attrs["manifest"] = {"adapter": "alpaca"}
        return frame

    def quotable(self, symbol):
        return symbol not in self.not_quotable

    def live_quote(self, symbol):
        self.calls.append(("quote", symbol))
        return {"bid": 99.0, "ask": 101.0, "ts": "2026-01-02T15:00:00+00:00", "source": "book"}

    def history_end(self, symbol):
        return self.ends.get(symbol)

    def instrument(self, symbol):
        return Instrument(adapter="alpaca", symbol=symbol, market_type=MarketType.EQUITY, name=symbol, base=symbol, quote="USD")

    def cost_model(self, instrument):
        return us_stock_cost_model(False).with_(half_spread_bps=self.half_spread, slippage_bps=0.5)


@pytest.fixture
def fake(pit, monkeypatch):
    f = FakeAlpaca()
    monkeypatch.setattr(crsp_adapter, "_alpaca", lambda: f)
    return f


def recent_tail(fake) -> None:
    """A tail that runs to yesterday, as a company still trading has."""
    fake.tail_days = pd.bdate_range(pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1))


def stitched_ids() -> list[str]:
    return [pit_id(91001), pit_id(91005, 2)]


# ---------------------------------------------------------------- the build

def test_pit_window_rules(pit):
    bars, meta = pit["bars"], pit["meta"]["instruments"]
    first = lambda i: bars[bars["permno"] == i]["date"].min()   # noqa: E731
    last = lambda i: bars[bars["permno"] == i]["date"].max()    # noqa: E731
    ids = sorted(meta, key=int)
    assert ids == ["1091001", "1091002", "1091003", "1091004", "1091005", "1091006", "1091007", "1091009", "1091010", "2091005"]       # 91008 left before the period
    assert len(set(ids)) == len(ids) and all(int(i) >= 1_000_000 for i in ids) and all(i.isdigit() for i in ids)
    assert first(1091001) == pd.Timestamp(FIRST_BAR) and first(1091006) == pd.Timestamp(FIRST_BAR)         # a member on the first day: warm-up bars
    assert first(1091002) == pd.Timestamp("2025-10-20")                                                    # joined late: nothing before it
    assert last(1091003) == pd.Timestamp("2025-11-14") and not meta["1091003"]["delisted"] and meta["1091003"]["ended"] == "left_index"     # left while trading
    assert last(1091004) == pd.Timestamp("2025-11-21") and meta["1091004"]["delisted"] and meta["1091004"]["ended"] == "delisted"
    assert last(1091001) == pd.Timestamp("2025-12-31") and {meta[k]["ended"] for k in ("1091001", "1091002", "2091005", "1091006", "1091007")} == {"member_at_end"}
    # a company that left and came back: two instruments, nothing in between, the second without warm-up
    assert first(1091005) == pd.Timestamp(FIRST_BAR) and last(1091005) == pd.Timestamp("2025-10-15") and meta["1091005"]["ended"] == "left_index"
    assert first(2091005) == pd.Timestamp("2025-11-03") and last(2091005) == pd.Timestamp("2025-12-31") and meta["2091005"]["ended"] == "member_at_end"
    assert (meta["1091005"]["permno"], meta["1091005"]["spell"], meta["2091005"]["permno"], meta["2091005"]["spell"]) == (91005, 1, 91005, 2)
    gap = pd.bdate_range("2025-10-16", "2025-11-02")
    assert not set(gap) & set(bars[bars["permno"].isin([1091005, 2091005])]["date"])
    s = pit["summary"]
    assert (s["instruments"], s["permnos"], s["permnos_with_more_than_one_spell"], s["instruments_that_are_later_spells"]) == (10, 9, 1, 1)
    assert (s["ended_member_at_end"], s["ended_left_index"], s["ended_delisted"]) == (5, 3, 2) and s["last_date"] == "2025-12-31"
    assert s["members_at_end_without_ticker"] == 0 and s["members_at_end_with_last_bar_before_last_member_day"] == 0
    assert bars["permno"].is_monotonic_increasing and bars.groupby("permno")["date"].apply(lambda x: x.is_monotonic_increasing).all()


def test_pit_total_return_levels_of_the_spells_are_anchored_independently(pit):
    bars = pit["bars"]
    raw = make_pit_raw()["sp500_daily"]
    price = lambda p, day: abs(float(raw[(raw["permno"] == p) & (raw["dlycaldt"] == dt.date.fromisoformat(day))]["dlyprc"].iloc[0]))   # noqa: E731
    one, two = bars[bars["permno"] == 1091005], bars[bars["permno"] == 2091005]
    assert one["close"].iloc[-1] == pytest.approx(price(91005, "2025-10-15"), rel=1e-12) and two["close"].iloc[-1] == pytest.approx(price(91005, "2025-12-31"), rel=1e-12)
    r1 = float(raw[(raw["permno"] == 91005) & (raw["dlycaldt"] == dt.date(2025, 11, 4))]["dlyret"].iloc[0])
    assert two["close"].iloc[1] / two["close"].iloc[0] - 1.0 == pytest.approx(r1, abs=1e-12)           # returns are the raw ones, and no return spans the gap


def test_pit_grace_row_makes_a_leaver_whose_next_row_is_its_delisting_a_delisted_instrument(pit):
    bars, meta = pit["bars"], pit["meta"]["instruments"]
    g = bars[bars["permno"] == 1091009].reset_index(drop=True)
    assert g["date"].iloc[-1] == pd.Timestamp("2025-11-10") and meta["1091009"]["ended"] == "delisted" and meta["1091009"]["grace_row"] and bool(g["delisted"].iloc[-1])
    assert g["close"].iloc[-1] == pytest.approx(g["close"].iloc[-2] * 0.8, rel=1e-9) and np.isnan(g["close_raw"].iloc[-1])       # the final-day return of -20 % is earned
    assert meta["1091009"]["member_last"] == "2025-11-07"
    n = bars[bars["permno"] == 1091010]                                                                 # its delisting row is not the next one: no grace
    assert n["date"].max() == pd.Timestamp("2025-11-05") and meta["1091010"]["ended"] == "left_index" and not meta["1091010"]["grace_row"] and not n["delisted"].any()
    assert not meta["1091003"]["grace_row"] and not meta["1091004"]["grace_row"]
    s = pit["summary"]
    assert s["delisted_through_the_last_day_grace"] == 1 and s["grace_row_return_min"] == pytest.approx(-0.2, abs=1e-4) and s["grace_row_return_mean"] == pytest.approx(-0.2, abs=1e-4)
    assert s["grace_row_max_calendar_days_after_last_member_day"] == 3


def test_pit_build_refuses_ids_that_could_collide_with_permnos(pit, monkeypatch):
    monkeypatch.setattr(crsp_cache, "PIT_OFFSET", 90_000)
    with pytest.raises(ValueError, match="collide"):
        crsp_cache.build_pit(FIRST_MEMBER, "2025-12-31", FIRST_BAR)


def test_pit_delisted_member_keeps_the_delisting_return_and_a_leaver_does_not_get_one(pit):
    bars = pit["bars"]
    dead = bars[bars["permno"] == 1091004].reset_index(drop=True)
    assert dead["close"].iloc[-1] == pytest.approx(dead["close"].iloc[-2] * 0.5, rel=1e-9) and np.isnan(dead["close_raw"].iloc[-1])
    assert dead["delisted"].sum() == 1 and bool(dead["delisted"].iloc[-1])
    raw = make_pit_raw()["sp500_daily"]
    left = bars[bars["permno"] == 1091003]
    assert left["close"].iloc[-1] == pytest.approx(float(raw[(raw["permno"] == 91003) & (raw["dlycaldt"] == dt.date(2025, 11, 14))]["dlyprc"].iloc[0]), rel=1e-12)
    assert not bars[bars["permno"].isin([1091001, 1091002, 1091003, 1091005, 2091005, 1091006, 1091007, 1091010])]["delisted"].any()


def test_pit_prices_end_2025_members_close_at_the_raw_price(pit):
    bars = pit["bars"]
    raw = make_pit_raw()["sp500_daily"]
    for i in (1091001, 1091002, 2091005, 1091006, 1091007):
        row = bars[(bars["permno"] == i) & (bars["date"] == "2025-12-31")].iloc[0]
        last = abs(float(raw[(raw["permno"] == i % 1_000_000) & (raw["dlycaldt"] == dt.date(2025, 12, 31))]["dlyprc"].iloc[0]))
        assert row["close"] == pytest.approx(last, rel=1e-12) and row["close_raw"] == pytest.approx(last, rel=1e-12)


def test_the_same_permno_has_identical_returns_in_both_universes(pit, monkeypatch, tmp_path):
    other = tmp_path / "snapshot"
    monkeypatch.setenv("MQLAB_DATA_DIR", str(other))
    write_raw(other, make_pit_raw())
    monkeypatch.setattr(_index_members, "UNIVERSE_2015", ())
    # the snapshot of 2025-10-01 holds every permno but 91002 (joins later); first bar as in the pit build
    crsp_cache.build("2025-10-01", FIRST_BAR)
    snap = pd.read_parquet(crsp_cache.bars_path("sp500_2025"))
    pitbars = pit["bars"]
    for i in (1091001, 1091003, 1091004, 1091005, 2091005, 1091006, 1091007, 1091009, 1091010):
        a = snap[snap["permno"] == i % 1_000_000].set_index("date")
        b = pitbars[pitbars["permno"] == i].set_index("date")
        common = a.index.intersection(b.index)
        assert len(common) > 20 or i == 1091005 or i == 2091005
        np.testing.assert_allclose(a["close"][common].pct_change().iloc[1:], b["close"][common].pct_change().iloc[1:], rtol=0, atol=1e-12)
        np.testing.assert_allclose(a["volume_raw"][common], b["volume_raw"][common])
    # 91003: the snapshot keeps its bars to the end of the data, the point-in-time series stops the day it left
    assert snap[snap["permno"] == 91003]["date"].max() == PIT_DAYS[-1] and pitbars[pitbars["permno"] == 1091003]["date"].max() == pd.Timestamp("2025-11-14")


def test_pit_members_on_dates_match_the_spells(pit):
    bars = pit["bars"]
    count = lambda d: int((bars["date"] == pd.Timestamp(d)).sum())   # noqa: E731
    assert count("2025-09-02") == 8 and count("2025-10-01") == 8                       # the members of the first member day, warm-up days included
    assert count("2025-10-20") == 8 and count("2025-11-03") == 9 and count("2025-11-06") == 8 and count("2025-11-10") == 8      # 91005 is out between 10-16 and 11-02; 91009 ends on the 10th
    assert count("2025-11-11") == 7 and count("2025-11-14") == 7 and count("2025-11-17") == 6 and count("2025-12-31") == 5
    # on every date at most one instrument of a permno has a bar
    both = bars.assign(p=bars["permno"] % 1_000_000).groupby(["date", "p"]).size()
    assert (both == 1).all()


def test_pit_aliases_prefer_the_2015_universe_ticker_then_the_end_2025_one(pit):
    aliases = json.loads(crsp_cache.aliases_path().read_text(encoding="utf-8"))
    # 91001: OLDA on the alias day (in the universe) beats PAA on 2025-12-31; 91005: PAE in both; 91002/91006/91007: end ticker; leavers: none.
    # every spell id carries its permno's ticker
    expect = {91001: "OLDA", 91005: "PAE", 91002: "PAB", 91006: "PAF", 91007: "PAG"}
    ids = {91001: ["1091001"], 91005: ["1091005", "2091005"], 91002: ["1091002"], 91006: ["1091006"], 91007: ["1091007"]}
    assert aliases == {**{str(p): t for p, t in expect.items()}, **{i: expect[p] for p, v in ids.items() for i in v}}
    assert pit["meta"]["instruments"]["1091001"]["ticker_end"] == "PAA" and "ticker_end" not in pit["meta"]["instruments"]["1091003"]
    assert "ticker_end" not in pit["meta"]["instruments"]["1091005"] and pit["meta"]["instruments"]["2091005"]["ticker_end"] == "PAE"


def test_a_snapshot_rebuild_keeps_the_pit_aliases_and_the_existing_entries(pit, monkeypatch):
    before = json.loads(crsp_cache.aliases_path().read_text(encoding="utf-8"))
    monkeypatch.setattr(crsp_cache, "members_on", lambda day: [91001, 91005])
    crsp_cache.build("2025-10-01", FIRST_BAR)
    after = json.loads(crsp_cache.aliases_path().read_text(encoding="utf-8"))
    assert after == before and after["91001"] == "OLDA"


def test_build_pit_summary_and_cli_are_aggregates_only(pit, capsys, monkeypatch):
    s = pit["summary"]
    assert s["rows"] == len(pit["bars"]) and s["bytes"] > 0 and set(s["instruments_with_bars_on_date"]) == {"1996-01-02", "2005-12-30", "2015-12-31", "2025-12-31"}
    assert s["instruments_with_bars_on_date"]["2025-12-31"] == 5 and s["build_seconds"] >= 0 and "median_half_spread_bps_by_year" in s
    monkeypatch.setattr(crsp_cache, "build_pit", lambda *a, **k: {"permnos": 7})
    assert crsp_cache.main(["build", "--universe", "sp500_pit"]) == 0
    assert '"permnos": 7' in capsys.readouterr().out
    assert crsp_cache.main(["status"]) == 0
    text = capsys.readouterr().out
    assert "bars_sp500_pit.parquet" in text and "91001" not in text and "PAA" not in text and "MADE UP" not in text


# ---------------------------------------------------------------- the adapter on the point-in-time universe

def test_pit_research_universe_lists_end_members_first_and_is_empty_without_the_cache(pit, monkeypatch, tmp_path):
    a = adapters.get("crsp")
    u = a.research_universes["sp500_pit"]
    ids = [int(s) for s in u["symbols"]]
    assert ids == [1091001, 1091002, 1091006, 1091007, 2091005, 1091003, 1091004, 1091005, 1091009, 1091010] and Crsp.research_universes.keys() == {"sp500_pit"}
    assert (u["interval"], u["start"], u["market_type"], u["has_funding"]) == ("1d", "1996-01-01", "equity", False) and "end" not in u and "inputs" not in u
    assert u["membership"] == "point_in_time" and u["live_instruments"] == 5
    for needle in ("as it was at each date", "no bars outside its membership window", "new member has no history before it joined", "frozen at the end-2025 list", "dated through 2025"):
        assert needle in u["description"].lower()
    assert u["note"] == u["description"]
    assert a.replication_universes == {}                                  # no snapshot built in this directory
    monkeypatch.setenv("MQLAB_DATA_DIR", str(tmp_path / "empty"))
    assert a.research_universes == {} and Crsp.research_universes == {} and not a.available()[0]


def test_pit_instruments_and_ids(pit):
    a = adapters.get("crsp")
    inst = a.instrument(pit_id(91001))
    assert inst.id == f"crsp:{pit_id(91001)}" and inst.meta["permno"] == 91001 and inst.meta["spell"] == 1 and inst.meta["universe"] == "sp500_pit" and "PAA" not in json.dumps(inst.to_dict())
    second = a.instrument(pit_id(91005, 2))
    assert second.meta["permno"] == 91005 and second.meta["spell"] == 2 and re.fullmatch(r"crsp:\d+", second.id)
    assert a.available() == (True, "") and a.quotable("91001") is False         # the plain id belongs to the snapshot (not built here)


def test_pit_history_inside_the_crsp_years_never_calls_alpaca(pit, fake):
    a = adapters.get("crsp")
    df = a.history(pit_id(91001), start="2025-09-01", end="2026-01-01")
    assert_canonical_bars(df, 80)
    assert not fake.calls
    assert df.index[-1] == SEAM and df.attrs["manifest"]["universe"] == "sp500_pit" and "stitch" not in df.attrs["manifest"]
    assert a.history(pit_id(91003)).index[-1] == pd.Timestamp("2025-11-14", tz="UTC") and not fake.calls
    assert a.history(pit_id(91003)).attrs["manifest"]["ended"] == "left_index" and not fake.calls            # no tail for a leaver, even with an open end
    assert a.history(pit_id(91005)).index[-1] == pd.Timestamp("2025-10-15", tz="UTC") and not fake.calls     # nor for the first spell of a company that came back


def test_the_stitch_is_continuous_at_the_seam_and_after_it_follows_alpacas_returns(pit, fake):
    a = adapters.get("crsp")
    df = a.history(pit_id(91001), start="2025-12-01", end="2026-02-01")
    assert_canonical_bars(df, 20)
    assert validate_frame(df, DataKind.BARS) is not None
    crsp = crsp_cache.load("sp500_pit").frame(1091001)
    ref = fake.history("PAA@2025", start=pd.Timestamp("2025-12-15", tz="UTC"), end=None)
    assert df.index[-1] == FakeAlpaca.TAIL_DAYS[-1] and df.loc[SEAM, "close"] == pytest.approx(crsp.loc[SEAM, "close"], rel=1e-12)
    tail = df[df.index > SEAM]
    assert len(tail) == len(FakeAlpaca.TAIL_DAYS) and tail.index.is_unique
    # the level is Alpaca's times crsp_close(seam)/alpaca_close(seam); every return from the seam on is Alpaca's own
    np.testing.assert_allclose(df["close"].loc[SEAM:].pct_change().iloc[1:], ref["close"].loc[SEAM:].pct_change().iloc[1:], rtol=0, atol=1e-12)
    np.testing.assert_allclose(tail["close"], ref["close"].loc[tail.index] * crsp.loc[SEAM, "close"] / ref.loc[SEAM, "close"], rtol=1e-12)
    np.testing.assert_allclose(tail["volume"] * tail["close"], ref["volume"].loc[tail.index] * ref["close"].loc[tail.index], rtol=1e-12)    # dollar volume is Alpaca's
    np.testing.assert_allclose(tail["close_raw"], ref["close_raw"].loc[tail.index])
    np.testing.assert_allclose(tail["volume_raw"], ref["volume"].loc[tail.index])
    assert (tail["high"] >= tail[["open", "close"]].max(axis=1)).all() and list(df.columns) == list(crsp_cache.BAR_COLUMNS)
    m = df.attrs["manifest"]
    assert m["stitch"]["status"] == "stitched" and m["stitch"]["tail_rows"] == len(tail) and m["stitch"]["used_last_common_day"] is False
    assert "PAA" not in json.dumps(m) and "Alpaca" in m["source"] and m["rows"] == len(df)
    assert m["sha256"] != a.history(pit_id(91001), start="2025-12-01", end="2026-01-05").attrs["manifest"]["sha256"]


def test_the_stitched_tail_is_fetched_once_per_process_and_end(pit, fake):
    a = adapters.get("crsp")
    for _ in range(3):
        a.history(pit_id(91001), start="1996-01-01", end=None)
        a.fetch(pit_id(91001), DataKind.BARS, pd.Timestamp("2025-12-01", tz="UTC"), None, "1d")
    assert [c[0] for c in fake.calls] == ["PAA@2025"]
    symbol, start, end, refresh = fake.calls[0]
    assert start == pd.Timestamp("2025-12-15", tz="UTC") and end == pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=1) and refresh is False
    a.history(pit_id(91001), end="2026-02-01")                      # an explicit end is its own key (and Alpaca's own disk-cache key)
    a.history(pit_id(91001), end="2026-02-01")
    assert len(fake.calls) == 2 and fake.calls[1][2] == pd.Timestamp("2026-02-01", tz="UTC")
    a.history(pit_id(91001), refresh=True)                            # a forward step wants fresh bars: refetched, flag passed on
    assert len(fake.calls) == 3 and fake.calls[2][3] is True


def test_the_seam_guard_rejects_a_mismatching_symbol_and_falls_back_to_crsp(pit, fake):
    fake.mismatch.add("PAF@2025")
    a = adapters.get("crsp")
    df = a.history(pit_id(91006), end="2026-02-01")
    assert df.index[-1] == SEAM and len(df) == len(pit["bars"][pit["bars"]["permno"] == 1091006])
    st = df.attrs["manifest"]["stitch"]
    assert st["status"] == "rejected_seam" and st["seam_median_abs_return_diff"] > 0.005 and "exceeds" in st["reason"]
    assert a.quotable(pit_id(91006)) is False and a.history_end(pit_id(91006)) == SEAM
    with pytest.raises(adapters.base.AdapterUnavailable):
        a.live_quote(pit_id(91006))
    report = a.stitch_report()
    assert report["members"] == 5 and report["rejected_seam"] == 1 and report["stitched"] == 4 and report["unresolved"] == 0
    assert report["seam_diff_max"] > 0.005 and report["seam_diff_median"] < 1e-9 and "PAF" not in json.dumps(report)


def test_a_missing_seam_day_uses_the_last_common_day(pit, fake):
    fake.skip_seam_day.add("PAE@2025")
    a = adapters.get("crsp")
    df = a.history(pit_id(91005, 2), start="2025-12-20", end="2026-02-01")
    st = df.attrs["manifest"]["stitch"]
    assert st["status"] == "stitched" and st["used_last_common_day"] is True and st["overlap_day"] == "2025-12-30"
    crsp = crsp_cache.load("sp500_pit").frame(2091005)
    ref = fake.history("PAE@2025", start=pd.Timestamp("2025-12-15", tz="UTC"), end=None)
    d = pd.Timestamp("2025-12-30", tz="UTC")
    np.testing.assert_allclose(df[df.index > SEAM]["close"], ref[ref.index > SEAM]["close"] * crsp.loc[d, "close"] / ref.loc[d, "close"], rtol=1e-12)
    assert a.stitch_report()["used_last_common_day"] == 1


def test_alpaca_unavailable_failing_or_unresolvable_gives_crsp_only_with_the_reason(pit, fake):
    a = adapters.get("crsp")
    fake.raises.add("PAG@2025")
    df = a.history(pit_id(91007), end="2026-02-01")
    assert df.index[-1] == SEAM and df.attrs["manifest"]["stitch"]["status"] == "unresolved" and "429" in df.attrs["manifest"]["stitch"]["reason"]
    assert a.quotable(pit_id(91007)) is True and not (pit["root"] / "crsp" / "stitch_state.json").exists()      # a passing failure is not a recorded fact
    fake.ok = (False, "missing credential(s): ALPACA_API_KEY")
    df = a.history(pit_id(91001), end="2026-02-01")
    assert df.index[-1] == SEAM and "alpaca unavailable" in df.attrs["manifest"]["stitch"]["reason"] and "ALPACA_API_KEY" in df.attrs["manifest"]["stitch"]["reason"]
    assert a.quotable(pit_id(91001)) is False and a.history_end(pit_id(91001)) is None           # alpaca is not available: no quote; nothing recorded to end it
    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(crsp_adapter, "_alpaca", lambda: (_ for _ in ()).throw(KeyError("no adapter 'alpaca'")))
        a._stitches.clear(), a._latest.clear()
        df = a.history(pit_id(91001), end="2026-02-01")
        assert df.index[-1] == SEAM and df.attrs["manifest"]["stitch"]["status"] == "unresolved" and "KeyError" in df.attrs["manifest"]["stitch"]["reason"]
        assert a.quotable(pit_id(91001)) is False
    finally:
        monkey.undo()


def test_no_stitch_for_companies_that_were_not_members_at_the_end(pit, fake):
    a = adapters.get("crsp")
    for p in (91003, 91004):
        df = a.history(pit_id(p), end="2026-12-01")
        assert "stitch" not in df.attrs["manifest"] and df.index[-1] < SEAM
        assert a.quotable(pit_id(p)) is False
        assert a.history_end(pit_id(p)) == df.index[-1]
    assert not fake.calls


def test_quotable_live_quote_and_history_end_delegate_to_alpaca(pit, fake):
    fake.not_quotable.add("PAB@2025")
    fake.ends["PAE@2025"] = pd.Timestamp("2026-01-09", tz="UTC")           # a company bought in January 2026
    a = adapters.get("crsp")
    assert a.quotable(pit_id(91001)) is True and a.quotable(pit_id(91002)) is False and a.quotable(pit_id(91003)) is False and a.quotable("91001") is False
    assert a.quotable(pit_id(91005)) is False and a.quotable(pit_id(91005, 2)) is True      # only the spell open at the end of 2025
    assert not fake.calls
    q = a.live_quote(pit_id(91001))
    crsp = crsp_cache.load("sp500_pit").frame(1091001)
    factor = crsp.loc[SEAM, "close"] / fake.history("PAA@2025", start=pd.Timestamp("2025-12-15", tz="UTC"), end=None).loc[SEAM, "close"]
    assert q["bid"] == pytest.approx(99.0 * factor) and q["ask"] == pytest.approx(101.0 * factor) and q["source"] == "book" and q["stitch_factor"] == pytest.approx(factor)
    assert ("quote", "PAA@2025") in fake.calls
    last_tail = FakeAlpaca.TAIL_DAYS[-1]
    stale = last_tail < pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=10)       # a tail that had stopped long before it was fetched ends there
    assert a.history_end(pit_id(91001)) == (last_tail if stale else None) and a.history_end(pit_id(91005, 2)) == pd.Timestamp("2026-01-09", tz="UTC")
    df = a.history(pit_id(91005, 2), end="2026-03-01")
    assert df.index[-1] == pd.Timestamp("2026-01-09", tz="UTC")             # Alpaca's own bars stop there


def test_pit_half_spreads_are_dated_through_2025_and_nan_after(pit, fake):
    a = adapters.get("crsp")
    index = pd.DatetimeIndex(pd.bdate_range("2025-12-22", "2026-01-12", tz="UTC"), name="ts")
    ids = [pit_id(91001), pit_id(91003), pit_id(91005, 2), pit_id(91005)]
    out = a.half_spreads(ids, index)
    assert out.shape == (len(index), 4) and list(out.columns) == ids
    assert out[ids[0]].loc[:SEAM].notna().all() and out[ids[0]].loc[SEAM + pd.Timedelta(days=1):].isna().all()
    np.testing.assert_allclose(out[ids[0]].dropna(), 10.0, rtol=1e-9)
    np.testing.assert_allclose(out[ids[2]].dropna(), 50.0, rtol=1e-9)
    assert out[ids[1]].isna().all() and out[ids[3]].isna().all()            # left the index on 2025-11-14 / 2025-10-15: no bar, no figure


def test_pit_cost_model_uses_the_alpaca_static_figure_for_stitched_members(pit, fake):
    a = adapters.get("crsp")
    m = a.cost_model(a.instrument(pit_id(91001)))
    assert m.half_spread_bps == pytest.approx(3.3) and m.slippage_bps == 0.5 and not fake.calls            # a lookup in alpaca's model, no request
    base = us_stock_cost_model(False)
    assert (m.fee_per_unit, m.fee_bps, m.impact_coeff, m.max_participation) == (base.fee_per_unit, base.fee_bps, base.impact_coeff, base.max_participation)
    assert a.cost_model(pit_id(91003)).half_spread_bps == pytest.approx(30.0)          # a leaver keeps the CRSP rule: its median
    fake.mismatch.add("PAF@2025")
    a.history(pit_id(91006), end="2026-02-01")                                          # the stitch is tried and rejected: that is recorded
    assert a.cost_model(pit_id(91006)).half_spread_bps == pytest.approx(60.0)          # not stitched: CRSP median too
    assert getattr(m, "half_spread_abs", None) in (None, 0, 0.0)


def test_a_backtest_through_lab_turns_a_leavers_position_into_cash_the_day_it_left(pit, fake):
    lab = Lab(str(pit["root"] / "lab.sqlite"))
    ids = [f"crsp:{pit_id(91003)}", f"crsp:{pit_id(91001)}"]
    result = lab.backtest("buy_and_hold", ids, FIRST_BAR, "2026-01-01", costs=CostModel(notes="frictionless"), liquidity=False, capital=1000.0, lag=1)
    a = adapters.get("crsp")
    left, live = (a.history(i.split(":")[1], end="2026-01-01")["close"] for i in ids)
    t0, t_end = left.index[1], left.index[-1]
    assert t_end == pd.Timestamp("2025-11-14", tz="UTC")
    expected = 500.0 * left[t_end] / left[t0] + 500.0 * live.iloc[-1] / live[t0]
    assert result.equity.iloc[-1] == pytest.approx(expected, rel=1e-9) and result.meta["positions_settled_at_series_end"] == 1
    assert result.weights[ids[0]].iloc[-1] == 0.0 and result.weights[ids[1]].iloc[-1] > 0.0 and not fake.calls


def test_backtest_inputs_over_the_seam_stitch_once_and_use_static_spreads_after_2025(pit, fake):
    lab = Lab(str(pit["root"] / "lab.sqlite"))
    ids = [f"crsp:{pit_id(91001)}", f"crsp:{pit_id(91003)}"]
    inputs = lab.backtest_inputs(ids, FIRST_BAR, "2026-02-01", "1d")
    assert inputs.prices.index[-1] == FakeAlpaca.TAIL_DAYS[-1] and inputs.prices[ids[0]].notna().loc["2025-12-31":].all()
    assert inputs.prices[ids[1]].loc["2025-11-17":].isna().all() and inputs.volumes is not None
    assert inputs.spreads[ids[0]].loc["2026-01-01":].isna().all() and inputs.spreads[ids[0]].loc[:"2025-12-31"].notna().all()
    assert inputs.models[ids[0]].half_spread_bps == pytest.approx(3.3)
    assert [c[0] for c in fake.calls] == ["PAA@2025"]                                  # closes, volumes, costs: one Alpaca request
    pa = lab.panel(ids, FIRST_BAR, "2026-02-01")
    assert pa.attrs["manifests"][0]["stitch"]["status"] == "stitched" and len(fake.calls) == 1


def test_pit_series_are_hash_stable_and_license_safe(pit, fake):
    a = adapters.get("crsp")
    one = a.history(pit_id(91001), end="2026-02-01").attrs["manifest"]
    two = a.history(pit_id(91001), end="2026-02-01").attrs["manifest"]
    assert one["sha256"] == two["sha256"] and one["adapter"] == "crsp" and one["bars_file_sha256"] == pit["meta"]["bars_sha256"]
    text = json.dumps(one)
    assert "PAA" not in text and "OLDA" not in text and "MADE UP" not in text


def test_nothing_that_decides_without_a_request_ever_calls_alpaca(pit, fake):
    a = adapters.get("crsp")
    u = a.research_universes["sp500_pit"]
    ids = list(u["symbols"])

    def everything():
        assert a.replication_universes == {} and a.research_universes["sp500_pit"]["symbols"] == ids
        quotable = {i: a.quotable(i) for i in ids}
        for i in ids:
            a.cost_model(i), a.cost_model(a.instrument(i)), a.history_end(i)
        index = pd.DatetimeIndex(pd.bdate_range("2025-12-01", "2026-01-12", tz="UTC"), name="ts")
        a.half_spreads(ids, index)
        return quotable
    before = everything()
    assert fake.calls == [] and fake.network == []
    assert [i for i, q in before.items() if q] == [str(i) for i in (1091001, 1091002, 1091006, 1091007, 2091005)]      # no record yet: every open spell with a ticker
    for i in stitched_ids():                                                  # now with recorded outcomes (a tail that ended, a rejection, an invalid series)
        a.history(i, end="2026-02-01")
    fake.mismatch.add("PAF@2025")
    fake.invalid.add("PAG@2025")
    recent_tail(fake)
    a.history(pit_id(91006), end="2026-02-01"), a.history(pit_id(91007), end="2026-02-01")
    before_calls = len(fake.calls)
    again = everything()
    assert len(fake.calls) == before_calls                                    # the same: no further request of any kind
    assert again[pit_id(91001)] is False and again[pit_id(91006)] is False and again[pit_id(91007)] is False       # tail ended / rejected / invalid


def test_quotable_follows_the_recorded_outcome_of_the_last_stitch(pit, fake):
    recent_tail(fake)
    a = adapters.get("crsp")
    state_file = pit["root"] / "crsp" / "stitch_state.json"
    assert not state_file.exists() and a.quotable(pit_id(91001)) is True and a.quotable(pit_id(91006)) is True     # no record yet: quotable
    a.history(pit_id(91001), end="2026-12-31")
    a.history(pit_id(91002), end="2026-12-31")
    fake.mismatch.add("PAF@2025")
    a.history(pit_id(91006), end="2026-12-31")
    fake.invalid.add("PAG@2025")
    a.history(pit_id(91007), end="2026-12-31")
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert {k: v["status"] for k, v in state.items()} == {pit_id(91001): "stitched", pit_id(91002): "stitched", pit_id(91006): "rejected_seam", pit_id(91007): "unresolved"}
    assert state[pit_id(91001)]["tail_ended"] is False and state[pit_id(91001)]["date"] == str(pd.Timestamp.now(tz="UTC").date())
    assert "non-positive" in state[pit_id(91007)]["reason"] and "PAG" not in json.dumps(state) and "PAF" not in json.dumps(state)
    assert [a.quotable(pit_id(p)) for p in (91001, 91002, 91006, 91007)] == [True, True, False, False]
    # the record outlives the process: forget everything in memory and it still answers, without a request
    a._stitches.clear(), a._latest.clear()
    n = len(fake.calls)
    assert [a.quotable(pit_id(p)) for p in (91001, 91002, 91006, 91007)] == [True, True, False, False] and len(fake.calls) == n
    assert a.history_end(pit_id(91006)) == SEAM and a.history_end(pit_id(91001)) is None
    # a company bought in 2026: its tail stops long before the day it was fetched
    fake.ends["PAB@2025"] = pd.Timestamp("2026-02-10", tz="UTC")
    a.history(pit_id(91002), end="2026-12-31", refresh=True)
    a._stitches.clear(), a._latest.clear()
    assert json.loads(state_file.read_text(encoding="utf-8"))[pit_id(91002)]["tail_ended"] is True
    assert a.quotable(pit_id(91002)) is False and a.history_end(pit_id(91002)) == pd.Timestamp("2026-02-10", tz="UTC")
    fake.ok = (False, "no key")
    assert a.quotable(pit_id(91001)) is False                                   # alpaca not available here: nothing to quote with


def test_a_passing_failure_is_remembered_in_process_only_and_an_empty_series_is_recorded(pit, fake):
    recent_tail(fake)
    a = adapters.get("crsp")
    state_file = pit["root"] / "crsp" / "stitch_state.json"
    fake.raises.add("PAA@2025")
    df = a.history(pit_id(91001), end="2026-12-31")
    assert df.attrs["manifest"]["stitch"]["status"] == "unresolved" and df.index[-1] == SEAM
    assert not state_file.exists() and a.quotable(pit_id(91001)) is True       # a rate limit must not make the company non-quotable
    assert a.history(pit_id(91001), end="2026-12-31").attrs["manifest"]["stitch"]["status"] == "unresolved" and len(fake.network) == 1      # not retried inside the process
    fake.raises.clear()
    a._stitches.clear(), a._latest.clear()                                      # the next process
    assert a.history(pit_id(91001), end="2026-12-31").attrs["manifest"]["stitch"]["status"] == "stitched"
    assert json.loads(state_file.read_text(encoding="utf-8"))[pit_id(91001)]["status"] == "stitched"
    fake.empty.add("PAB@2025")                                                  # an empty series is a fact about the data: recorded with its date
    a.history(pit_id(91002), end="2026-12-31")
    rec = json.loads(state_file.read_text(encoding="utf-8"))[pit_id(91002)]
    assert rec["status"] == "unresolved" and "no bars" in rec["reason"] and rec["date"] == str(pd.Timestamp.now(tz="UTC").date()) and a.quotable(pit_id(91002)) is False
    fake.empty.clear()                                                          # retried on a later attempt, and the record follows
    a._stitches.clear(), a._latest.clear()
    fake._disk.clear()
    a.history(pit_id(91002), end="2026-12-31")
    assert json.loads(state_file.read_text(encoding="utf-8"))[pit_id(91002)]["status"] == "stitched" and a.quotable(pit_id(91002)) is True
    assert "PAA" not in state_file.read_text(encoding="utf-8")


def test_a_second_process_on_the_same_day_reads_alpacas_disk_cache(pit, fake):
    a = adapters.get("crsp")
    a.history(pit_id(91001), start="1996-01-01")
    a.history(pit_id(91005, 2), start="1996-01-01")
    first = list(fake.network)
    assert [k[0] for k in first] == ["PAA@2025", "PAE@2025"]
    for _ in range(3):                                                           # the 15-minute paper task: a new process each time
        a._stitches.clear(), a._latest.clear()
        df = a.history(pit_id(91001), start="1996-01-01")
        assert df.index[-1] == FakeAlpaca.TAIL_DAYS[-1] and df.attrs["manifest"]["stitch"]["status"] == "stitched"
        a.history(pit_id(91005, 2), start="1996-01-01")
    assert fake.network == first and len(fake.calls) == 8                       # same (symbol, start, end) keys every time: all hits
    assert len({(c[0], c[1], c[2]) for c in fake.calls}) == 2
    a.history(pit_id(91001), start="1996-01-01", refresh=True)                   # a forward step asks for fresh bars: that one goes to the network
    assert len(fake.network) == 3 and fake.network[-1][0] == "PAA@2025"


def test_only_an_answer_from_alpaca_is_ever_written_to_the_state_file(pit, fake):
    from mqlab.http import HttpError
    import requests
    recent_tail(fake)
    a = adapters.get("crsp")
    state_file = pit["root"] / "crsp" / "stitch_state.json"
    blocked = {"PAA@2025": HttpError("https://data.alpaca.markets/x", None, "ConnectionError('blocked')"),      # no network (MQLAB_OFFLINE, a firewall)
               "PAB@2025": requests.ConnectionError("blocked"), "PAF@2025": PermissionError("socket blocked"),
               "PAG@2025": requests.exceptions.JSONDecodeError("Expecting value", "<html>proxy</html>", 0),       # a proxy page, not Alpaca's answer
               "PAE@2025": HttpError("https://data.alpaca.markets/x", 503, "unavailable")}
    fake.raise_exc.update(blocked)
    for i in [pit_id(91001), pit_id(91002), pit_id(91006), pit_id(91007), pit_id(91005, 2)]:
        assert a.history(i, end="2026-12-31").attrs["manifest"]["stitch"]["status"] == "unresolved"
        assert a.quotable(i) is True
    assert not state_file.exists()                                                  # nothing written, and nothing made non-quotable
    fake.raise_exc.clear()
    fake.raise_exc["PAA@2025"] = HttpError("https://data.alpaca.markets/x", 404, "unknown symbol")           # Alpaca answered: no such symbol
    a._stitches.clear(), a._latest.clear()
    a.history(pit_id(91001), end="2026-12-31")
    rec = json.loads(state_file.read_text(encoding="utf-8"))
    assert list(rec) == [pit_id(91001)] and rec[pit_id(91001)]["status"] == "unresolved" and rec[pit_id(91001)]["date"] and a.quotable(pit_id(91001)) is False
