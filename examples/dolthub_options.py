"""Reproducible example - a covered call (buy-write) on SPY from real option quotes, 2020-2025.

Fully specified before any result was seen, and never tuned:

  * Hold SPY (dividends reinvested). On each roll date sell one call per share held: in the FIRST listed expiration at
    least 21 days out, the call whose quoted delta is nearest 0.30 (it must be within 0.10 - the source's strike grid
    is sparse - otherwise nothing is sold that day and the next snapshot is tried).
  * The call is sold AT THE QUOTED BID of that day's snapshot, pays the published $0.65 per contract, and is held to
    expiry, where it settles at intrinsic value against SPY's real close (a call at least $0.01 in the money is
    assigned; it is booked as its cash equivalent).
  * The next roll date is the first snapshot on or after that expiry that is also a trading session.

Why 21 days: the source quotes three expirations a day, about 2, 4 and 7-9 weeks out; "at least 21 days" is the
4-week one. No look-ahead: the contract is chosen from, and sold at, the same end-of-day snapshot; nothing later is used.

Engine: `mqlab.engines.vector.run_weights` with lag 0 (the snapshot is both the information and the tradable quote).
Each call is an instrument with two real prices - the entry-day mid and the settlement value on its final bar - and
its cost model carries that day's real half-spread (`cost_at_quote`), so the engine's fill is exactly the bid. The
source re-centres its strike grid daily, so the sold contract is almost never quoted again: between entry and expiry
the call is carried at its entry mid (a stale mark - daily drawdowns inside a cycle are those of the stock leg alone).
A direct trade ledger (plain arithmetic, no engine) is computed alongside as a cross-check.

Not modelled: early exercise (deep in-the-money calls before SPY's ex-dividend dates), the stock commissions of an
actual assignment and re-purchase (only the net cash is rebalanced), margin, taxes.

    python examples/dolthub_options.py        # the first run makes about 70 slow requests; later runs use the cache
"""
import json

import numpy as np
import pandas as pd

from mqlab import Lab
from mqlab.adapters.dolthub_options import COMMISSION, MULTIPLIER, intrinsic_value, select_contract
from mqlab.costs import ZERO
from mqlab.engines.vector import run_weights

START, END = "2020-01-01", "2026-01-01"
TARGET_DELTA, DELTA_TOLERANCE, MIN_DAYS = 0.30, 0.10, 21
ROLL_WINDOW_DAYS = 5             # calendar days of snapshots read per request when looking for the next roll date
CAPITAL = 1_000_000.0
STOCK = "yahoo:SPY"
KEYS = ("total_return", "cagr", "volatility", "sharpe", "max_drawdown")


def build_trades(lab: Lab, underlying: str = "SPY", start: str = START, end: str = END) -> tuple[list[dict], dict, pd.DataFrame]:
    """The roll schedule and the contracts sold, decided day by day from that day's chain only."""
    opt = lab.adapter("dolthub_options")
    spot = opt.underlying_closes(underlying, start, end)
    sessions = spot.index
    end_day, window = pd.Timestamp(end, tz="UTC"), pd.Timedelta(days=ROLL_WINDOW_DAYS)
    trades, skipped, cursor = [], {"snapshots_with_no_suitable_contract": 0, "stale_snapshots_on_non_trading_days": 0, "windows_with_no_snapshot": 0}, pd.Timestamp(start, tz="UTC")
    while cursor < end_day:
        chains = lab.history(f"dolthub_options:{underlying}", "chain", cursor, cursor + window)     # one request: the snapshots of the next few days
        day, pick = None, None
        for day in sorted(set(chains.index)):                          # in date order; stop at the first day with a suitable call
            if day not in sessions:                                    # stamped on a holiday or a Saturday: the quotes are a previous close's
                skipped["stale_snapshots_on_non_trading_days"] += 1
                continue
            pick = select_contract(chains[chains.index == day], "call", TARGET_DELTA, MIN_DAYS, DELTA_TOLERANCE)
            if pick is not None:
                break
            skipped["snapshots_with_no_suitable_contract"] += 1
        if pick is None:
            skipped["windows_with_no_snapshot"] += int(chains.empty)
            cursor += window
            continue
        expiry = pd.Timestamp(pick["expiry"], tz="UTC")
        if expiry >= end_day or expiry > sessions[-1]:
            break                                                      # it would settle outside the window: stop here
        settle_day = sessions[sessions <= expiry][-1]
        # the strike is in the share units of the quote date: bring the settlement close into those units
        close = round(float(spot.at[settle_day, "close_raw"]) * opt.split_factor(underlying, day), 4)
        trades.append({"date": day, "symbol": pick["symbol"], "expiry": expiry, "settle_day": settle_day, "strike": float(pick["strike"]),
                       "delta": float(pick["delta"]), "dte": float(pick["dte"]), "bid": float(pick["bid"]), "ask": float(pick["ask"]),
                       "spot": float(spot.at[day, "close_unadjusted"]), "close_at_expiry": close,
                       "settlement_value": round(intrinsic_value("call", float(pick["strike"]), close), 4)})
        cursor = expiry                                                # next roll: the first snapshot on or after this expiry
    return trades, skipped, spot


def main() -> dict:
    lab = Lab()
    opt = lab.adapter("dolthub_options")
    trades, skipped, spot = build_trades(lab)
    days = spot.index[(spot.index >= trades[0]["date"]) & (spot.index <= trades[-1]["settle_day"])]
    total_return_index = spot.loc[days, "close"]

    # ---- the panel the bar engine sees: SPY, and each call from its entry mid to its settlement value ----------
    prices = pd.DataFrame({STOCK: total_return_index})
    weights = pd.DataFrame({STOCK: np.nan}, index=days)
    stock_model = lab.adapter("yahoo").cost_model(lab.instrument(STOCK)).with_(financing_bps_annual=0.0)   # a paid-for holding plus a covered short call: the
    models, at_mid = {STOCK: stock_model}, {STOCK: ZERO}                                                    # premium is not a loan, so no leverage charge
    for t in trades:
        column = f"dolthub_options:{t['symbol']}"
        mid = (t["bid"] + t["ask"]) / 2.0
        mark = pd.Series(np.nan, index=days)
        mark[(days >= t["date"]) & (days < t["settle_day"])] = mid          # stale entry mark: the source does not quote it again
        mark[t["settle_day"]] = t["settlement_value"]
        prices[column] = mark
        weights[column] = np.nan
        weights.at[t["date"], STOCK] = 1.0
        weights.at[t["date"], column] = -mid / t["spot"]                      # one call per share: short option value as a share of equity
        models[column] = opt.cost_at_quote(opt.instrument(t["symbol"]), t["bid"], t["ask"])
        at_mid[column] = ZERO

    def run(w, costs):
        return run_weights(prices, w, costs, capital=CAPITAL, periods_per_year=252.0, lag=0)

    net = run(weights, models)
    frictionless = run(weights, at_mid)
    hold = pd.DataFrame(np.nan, index=days, columns=prices.columns)
    hold.at[days[0], STOCK] = 1.0
    benchmark = run(hold, models)

    # ---- the same trades as a plain ledger (no engine): per share, premium at the bid, intrinsic paid at expiry ---
    equity, checkpoint, premium, paid, commission = CAPITAL, days[0], 0.0, 0.0, 0.0
    for t in trades:
        equity *= total_return_index[t["date"]] / total_return_index[checkpoint]                # stock only, between an expiry and the next roll
        shares = equity / t["spot"]
        premium += shares * t["bid"]
        paid += shares * t["settlement_value"]
        commission += shares / MULTIPLIER * COMMISSION
        equity *= total_return_index[t["settle_day"]] / total_return_index[t["date"]] + (t["bid"] - t["settlement_value"] - COMMISSION / MULTIPLIER) / t["spot"]
        checkpoint = t["settle_day"]
    ledger_return = equity / CAPITAL - 1.0

    assigned = [t for t in trades if t["settlement_value"] >= 0.01]
    spread = np.array([t["ask"] - t["bid"] for t in trades])
    bids = np.array([t["bid"] for t in trades])

    def pick(r):                                                       # total return from the equity curve, so the first bar's costs count
        return {**{k: r.metrics[k] for k in KEYS}, "total_return": float(r.equity.iloc[-1] / CAPITAL - 1.0)}

    return {
        "market": "option", "engines": [net.engine], "fidelity": "quotes at entry, computed settlement at expiry", "window": [START, END],
        "simulated": [str(days[0].date()), str(days[-1].date())],
        "strategy": f"SPY covered call: sell the call nearest {TARGET_DELTA} delta (within {DELTA_TOLERANCE}) in the first expiration at least {MIN_DAYS} "
                    "days out, at the quoted bid, hold to expiry, settle at intrinsic value, roll on the first snapshot on or after expiry",
        "n_trades": net.n_trades, "calls_sold": len(trades), "metrics": net.metrics, "costs": net.costs,
        "roll_dates_with_no_suitable_contract": skipped["snapshots_with_no_suitable_contract"], "skipped": skipped,
        "outcomes": {"expired_worthless": len(trades) - len(assigned), "assigned_in_the_money": len(assigned),
                     "premium_collected_usd": premium, "paid_at_settlement_usd": paid, "option_commissions_usd": commission,
                     "mean_days_to_expiry": float(np.mean([t["dte"] for t in trades])), "mean_delta_sold": float(np.mean([t["delta"] for t in trades])),
                     "mean_premium_pct_of_spot": float(np.mean([t["bid"] / t["spot"] for t in trades])),
                     "mean_quoted_spread_usd": float(spread.mean()), "mean_spread_pct_of_bid": float((spread / bids).mean())},
        "comparison": {"covered_call_net": pick(net), "covered_call_at_mid_no_costs": pick(frictionless), "spy_buy_and_hold_net": pick(benchmark)},
        "ledger_cross_check": {"total_return_direct_arithmetic": ledger_return, "total_return_engine": float(net.equity.iloc[-1] / CAPITAL - 1.0),
                               "difference": float(net.equity.iloc[-1] / CAPITAL - 1.0 - ledger_return),
                               "note": "the ledger has no stock trading costs; the engine pays them when premium is reinvested and losses are covered"},
        "first_trades": [{k: (str(v.date()) if isinstance(v, pd.Timestamp) else v) for k, v in t.items()} for t in trades[:3]],
        "caveats": ["the call is carried at its entry mid until expiry (the source never quotes it again): no intra-cycle option marks",
                    "early exercise, assignment mechanics (stock commissions) and margin are not modelled",
                    "no volume or open interest in the data: fills at the quoted bid are assumed available for the size traded",
                    "snapshots are Monday/Wednesday/Friday until August 2024, so a roll can wait up to three sessions after an expiry"],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
