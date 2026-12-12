"""Reproducible example — GB market index versus imbalance (system) price, December 2020 to March 2021 (Elexon BMRS).

The position: trade 1 MWh in the short-term market for a half-hour settlement period and deliberately leave it open,
so it is cashed out at the System Price.
    entry    = Market Index Price   (GBP/MWh; the volume-weighted price of trades before gate closure)
    settle   = System Price         (GBP/MWh; the single imbalance price for that period)
    quantity = +1 MWh (bought, left long: gains when the system price is higher) or -1 MWh (sold, left short)
`run_spread` pays quantity x (settle - entry) per period, less the adapter's per-MWh fee and slippage on the entry leg.

NO LOOK-AHEAD: the sign for settlement period k of day D is the sign of the average (system price - market index) of
the SAME period k over the previous 28 settlement days (at least 14 of them present). The newest input is period k of
day D-1, published about a day before D's gate closure for period k (one hour before the period). One caveat that
cannot be removed with public data: history holds the latest settlement run of each system price, which can differ
slightly from the indicative price that was on screen at the time.

Also shown: the same rule without costs, and "always long" / "always short" for scale. The window is fixed and
includes 8 January 2021, when the System Price reached GBP 4,000/MWh; nothing was tuned, and a loss is a fine result.
This is research on published prices: only a BSC Party (or a customer of one) is settled at them.

    python examples/elexon.py
"""
import json

import numpy as np
import pandas as pd

from mqlab import adapters
from mqlab.costs import ZERO
from mqlab.engines.spread import run_spread

SYMBOL = "GB"
WINDOW = dict(start="2020-12-01", end="2021-04-01", interval="30m")     # one request per settlement day: 121 days
LOOKBACK_DAYS = 28
MIN_DAYS = 14
CAPITAL = 100_000.0       # GBP; only scales percentage figures
PERIODS_PER_YEAR = 17_520.0


def quantity(frame: pd.DataFrame) -> pd.Series:
    """+1 / -1 / 0 MWh per settlement period, decided only from the same period on earlier settlement days."""
    spread = frame["system_price"] - frame["market_index"]
    table = pd.DataFrame({"day": pd.to_datetime(frame["settlement_date"]).to_numpy(), "period": frame["settlement_period"].to_numpy(), "spread": spread.to_numpy()})
    by_day = table.pivot(index="day", columns="period", values="spread")
    by_day = by_day.reindex(pd.date_range(by_day.index.min(), by_day.index.max(), freq="D"))
    trailing = by_day.shift(1).rolling(LOOKBACK_DAYS, min_periods=MIN_DAYS).mean()          # shift(1): days strictly before D
    sign = np.sign(trailing).stack().rename("q")
    looked_up = table.join(sign, on=["day", "period"])["q"].fillna(0.0)
    return pd.Series(looked_up.to_numpy(), index=frame.index, name="quantity")


def _brief(result) -> dict:
    m = result.metrics
    return {"total_pnl_gbp": round(m["total_pnl"], 2), "pnl_per_mwh_gbp": round(m["pnl_per_unit"], 3), "mwh": m["units_traded"],
            "period_win_rate": round(m["period_win_rate"], 4), "worst_period_pnl_gbp": round(m["worst_period_pnl"], 2),
            "fees_gbp": round(result.costs["fees"], 2), "slippage_gbp": round(result.costs["spread_slippage_impact"], 2)}


def main() -> dict:
    adapter = adapters.get("elexon")
    instrument = adapter.instrument(SYMBOL)
    frame = adapter.history(SYMBOL, "curve", **WINDOW)
    costs = adapter.cost_model(instrument)
    entry, settle, q = frame["market_index"], frame["system_price"], quantity(frame)
    args = dict(capital=CAPITAL, periods_per_year=PERIODS_PER_YEAR)
    net = run_spread(entry, settle, q, costs, meta={"rule": f"sign of trailing {LOOKBACK_DAYS}-day mean spread, same settlement period"}, **args)
    free = run_spread(entry, settle, q, ZERO, **args)
    active = q != 0
    long_only = run_spread(entry, settle, active.astype(float), costs, **args)
    short_only = run_spread(entry, settle, -active.astype(float), costs, **args)

    pnl = net.equity.diff().fillna(net.equity.iloc[0] - CAPITAL)
    worst = pnl.idxmin()
    spread = (settle - entry).dropna()
    manifest = frame.attrs["manifest"]
    return {
        "market": "power", "engines": [net.engine], "fidelity": net.fidelity, "instrument": instrument.id, "window": WINDOW, "rows": int(len(frame)),
        "attribution": instrument.meta["attribution"], "n_trades": net.n_trades, "metrics": net.metrics, "costs": net.costs,
        "comparison": {"rule_net": _brief(net), "rule_no_costs": _brief(free), "always_long_net": _brief(long_only), "always_short_net": _brief(short_only)},
        "worst_period": {"ts": worst.isoformat(), "settlement_date": frame.loc[worst, "settlement_date"], "settlement_period": int(frame.loc[worst, "settlement_period"]),
                         "quantity_mwh": float(q[worst]), "market_index": float(entry[worst]), "system_price": float(settle[worst]), "pnl_gbp": round(float(pnl[worst]), 2)},
        "spread_facts": {"periods_with_both_prices": int(len(spread)), "mean_market_index": round(float(entry[spread.index].mean()), 2),
                         "mean_system_price": round(float(settle[spread.index].mean()), 2), "mean_spread": round(float(spread.mean()), 3),
                         "share_system_above_index": round(float((spread > 0).mean()), 4), "max_system_price": float(settle.max()),
                         "periods_long": int((q > 0).sum()), "periods_short": int((q < 0).sum()), "first_traded_period": q[q != 0].index[0].isoformat()},
        "assumptions": {"size_mwh_per_period": 1.0, "fee_gbp_per_mwh": costs.fee_per_unit, "slippage_bps_of_index_price": costs.slippage_bps,
                        "not_modelled": "credit cover, BSC Party charges, market access (licensed parties only), settlement-run revisions"},
        "data": [{k: manifest.get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")}],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
