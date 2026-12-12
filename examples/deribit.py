"""Reproducible example — Deribit dated futures and options held to expiry, on real data from the second half of 2024.

(a) Basis and cash-and-carry. The December 2024 quarterly future (BTC-27DEC24) against Binance spot and the Deribit
    perpetual, sampled at 08:00 UTC (Deribit's settlement time): the annualised basis on the first of each month, and
    what buying one bitcoin on Binance and shorting one bitcoin of the future on 28 June earned by delivery, after
    fees. Run through the bar engine (`run_weights`): the future is an instrument whose last bar is its real delivery
    price, so the short is cash-settled there, and the spot is sold at the same 08:00 sample. The engine does not
    know about Deribit's delivery fee, so a direct ledger that includes it is shown next to the engine's result.

(b) Weekly at-the-money straddles held to expiry. Every Friday at 12:00 UTC, the straddle expiring the next Friday at
    the strike nearest the index, priced at the FIRST REAL TRADE of each leg in the following hour, converted to USD at
    that trade's index, settled at the published delivery price. The ledger is computed directly (no engine: the payoff
    is not a [0, 1] bet and one trade per week is not a bar series) with the venue's option fee formula, the delivery
    fee and the adapter's stated spread assumption. Realised volatility over the week is compared with the traded
    implied volatility. Nothing here is tuned; the rules were fixed before looking at the result.

    python examples/deribit.py
"""
import json

import numpy as np
import pandas as pd

from mqlab import Lab
from mqlab.costs import ZERO
from mqlab.engines.vector import run_weights

FUTURE = "BTC-27DEC24"
START, END = "2024-06-28", "2024-12-28"
SPOT_ID, FUT_ID = "binance_spot:BTCUSDT", f"deribit:{FUTURE}"
ENTRY_HOUR = 12                                   # straddles: Fridays 12:00 UTC, first trade of each leg within the next hour
FRIDAYS = pd.date_range("2024-06-28", "2024-12-20", freq="7D", tz="UTC")


def at_0800(bars: pd.DataFrame) -> pd.Series:
    """The price at 08:00 UTC each day: the close of the hourly bar that starts at 07:00."""
    return bars.loc[bars.index.hour == 7, "close"]


def basis_and_carry(lab: Lab) -> tuple[dict, object]:
    deribit, binance = lab.adapter("deribit"), lab.adapter("binance_spot")
    inst = deribit.instrument(FUTURE)
    expiry = pd.Timestamp(inst.expiry)
    future = deribit.history(FUTURE, "bars", START, END, "1h")
    perp = deribit.history("BTC-PERPETUAL", "bars", START, END, "1h")
    spot = binance.history("BTCUSDT", "bars", START, "2025-01-01", "1h")       # a few days past expiry, so the engine sees the future's series end
    panel = pd.DataFrame({SPOT_ID: at_0800(spot), FUT_ID: at_0800(future)})
    final = panel[FUT_ID].last_valid_index()
    missing = int(panel.loc[:final, FUT_ID].isna().sum())                       # days the future did not trade between 07:00 and 08:00
    panel = panel[panel[FUT_ID].notna() | (panel.index > final)]
    perp_0800 = at_0800(perp)

    def basis_row(ts: pd.Timestamp) -> dict:
        days = (expiry - (ts + pd.Timedelta(hours=1))).total_seconds() / 86400
        f, s, p = panel.at[ts, FUT_ID], panel.at[ts, SPOT_ID], perp_0800.get(ts, np.nan)
        return {"date": str(ts.date()), "days_to_expiry": round(days, 1), "spot": s, "perpetual": p, "future": f, "basis_vs_spot": f / s - 1,
                "annualised_basis_vs_spot": (f / s - 1) * 365 / days, "annualised_basis_vs_perpetual": (f / p - 1) * 365 / days}

    firsts = [panel.index[0]] + [ts for ts in panel.index[:panel.index.get_loc(final)] if ts.day == 1]
    entry = panel.index[0]
    s0, f0, s1, delivery = panel.at[entry, SPOT_ID], panel.at[entry, FUT_ID], panel.at[final, SPOT_ID], panel.at[final, FUT_ID]
    models = {SPOT_ID: binance.cost_model(binance.instrument("BTCUSDT")), FUT_ID: deribit.cost_model(inst)}
    # Equal quantities: +1 BTC of spot, -1 BTC of the future. Sized at the execution bar (lag=0: a static position, no signal),
    # then left to drift (NaN) so the quantities stay equal; the spot is sold on the bar where the future delivers.
    weights = pd.DataFrame(np.nan, index=panel.index, columns=[SPOT_ID, FUT_ID])
    weights.loc[entry] = [1.0, -f0 / s0]
    weights.loc[final, SPOT_ID] = 0.0
    weights.loc[weights.index > final] = 0.0
    carry = run_weights(panel, weights, models, capital=1_000_000.0, periods_per_year=365.0, lag=0)
    frictionless = run_weights(panel, weights, ZERO, capital=1_000_000.0, periods_per_year=365.0, lag=0)

    days_held = (expiry - (entry + pd.Timedelta(hours=1))).total_seconds() / 86400
    spot_model, fut_model = models[SPOT_ID], models[FUT_ID]
    ledger = {
        "spot_bought_at": s0, "future_sold_at": f0, "spot_sold_at": s1, "future_delivery_price": delivery,
        "gross_usd_per_btc": (f0 - delivery) + (s1 - s0),
        "spot_fees": spot_model.fee(s0, 1.0) + spot_model.fee(s1, 1.0), "spot_spread_slippage": (s0 + s1) * spot_model.execution_frac(price=s0),
        "future_entry_fee": fut_model.fee(f0, 1.0), "future_entry_spread_slippage": f0 * fut_model.execution_frac(price=f0),
        "future_delivery_fee": deribit.delivery_fee(inst, delivery, delivery, 1.0),
    }
    ledger["costs_usd_per_btc"] = sum(v for k, v in ledger.items() if "fee" in k or "spread" in k)
    ledger["net_usd_per_btc"] = ledger["gross_usd_per_btc"] - ledger["costs_usd_per_btc"]
    ledger["net_return_on_spot_outlay"] = ledger["net_usd_per_btc"] / s0
    ledger["net_return_annualised"] = ledger["net_return_on_spot_outlay"] * 365 / days_held
    out = {
        "future": FUTURE, "sampled_at": "08:00 UTC (close of the 07:00 hourly bar); spot = Binance BTCUSDT", "days_future_had_no_trade_in_that_hour": missing,
        "delivery_price_vs_binance_spot_at_expiry": delivery / s1 - 1, "basis_on_first_of_month": [basis_row(ts) for ts in firsts],
        "cash_and_carry": {
            "entry": str(entry + pd.Timedelta(hours=1)), "delivery": str(expiry), "days_held": round(days_held, 1),
            "locked_in_basis_at_entry": f0 / s0 - 1, "locked_in_basis_annualised": (f0 / s0 - 1) * 365 / days_held,
            "engine_total_return_net": float(carry.equity.iloc[-1] / 1_000_000.0 - 1), "engine_total_return_frictionless": float(frictionless.equity.iloc[-1] / 1_000_000.0 - 1),
            "engine_positions_settled_at_delivery": carry.meta["positions_settled_at_series_end"], "engine_max_drawdown": carry.metrics["max_drawdown"],
            "direct_ledger_per_btc_including_delivery_fee": ledger,
            "note": "The engine charges trading fees and spread but not the 0.025% delivery fee, so its net return is higher than the direct ledger's by about "
                    "that amount. Margin on the short future is not modelled: the mark-to-market drawdown above would have had to be funded.",
        },
    }
    return out, carry


def weekly_straddles(lab: Lab) -> dict:
    deribit = lab.adapter("deribit")
    perp = deribit.history("BTC-PERPETUAL", "bars", START, END, "1h")["close"]
    deliveries = deribit.history("BTC-DELIVERY", "curve", "2024-07-01", END, "1d")["delivery_price"]
    rows, unusable = [], []
    for friday in FRIDAYS:
        t0 = friday + pd.Timedelta(hours=ENTRY_HOUR)
        expiry_day = friday + pd.Timedelta(days=7)
        expiry = expiry_day + pd.Timedelta(hours=8)
        tape = deribit.history("BTC-OPTIONS", "trades", t0, t0 + pd.Timedelta(hours=1), "native")
        chain = tape[tape["expiry"] == expiry_day.strftime("%Y-%m-%d")]
        if chain.empty:
            unusable.append({"entry": str(t0), "reason": "no trade in any option of that expiry in the hour"})
            continue
        index0 = float(tape["index_price"].iloc[0])                                    # the index on the first option print after 12:00
        strike = min(sorted(chain["strike"].unique()), key=lambda k: abs(k - index0))   # nearest strike that printed (a proxy for the listed grid)
        legs = {kind: chain[(chain["strike"] == strike) & (chain["option_type"] == kind)] for kind in ("call", "put")}
        if legs["call"].empty or legs["put"].empty:
            unusable.append({"entry": str(t0), "strike": strike, "reason": "the " + " and ".join(k for k, v in legs.items() if v.empty) + " did not trade in the hour"})
            continue
        inst = deribit.instrument(legs["call"]["instrument"].iloc[0])                 # call and put of one series share fee rate and tick
        delivery = float(deliveries.loc[expiry])
        premium = fees = spread = delivery_fees = payoff = 0.0
        ivs, times = [], []
        for kind, trades in legs.items():
            trade = trades.iloc[0]
            model = deribit.cost_model(inst, underlying_price=float(trade["index_price"]))
            value = max(0.0, (delivery - strike) if kind == "call" else (strike - delivery))
            premium += float(trade["price"])
            fees += model.fee(float(trade["price"]), 1.0)
            spread += float(trade["price"]) * model.execution_frac(price=float(trade["price"]))
            delivery_fees += deribit.delivery_fee(inst, value, delivery, 1.0)
            payoff += value
            ivs.append(float(trade["iv"]))
            times.append(trades.index[0])
        path = perp[(perp.index >= t0 - pd.Timedelta(hours=1)) & (perp.index < expiry)]   # hourly closes from 12:00 to the 08:00 expiry
        moves = np.log(path).diff().dropna()
        realised = float(np.sqrt((moves ** 2).mean() * 24 * 365))
        costs = fees + spread + delivery_fees
        rows.append({
            "entry": str(t0), "expiry": str(expiry), "strike": strike, "index_at_entry": index0, "minutes_to_call_trade": (times[0] - t0).total_seconds() / 60,
            "minutes_to_put_trade": (times[1] - t0).total_seconds() / 60, "premium_usd": premium, "premium_pct_of_index": premium / index0,
            "implied_vol": float(np.mean(ivs)), "realised_vol": realised, "delivery_price": delivery, "payoff_usd": payoff, "trade_fees": fees,
            "delivery_fees": delivery_fees, "assumed_spread": spread, "short_gross": premium - payoff, "short_net": premium - payoff - costs,
            "long_net": payoff - premium - costs,
        })
    ledger = pd.DataFrame(rows)
    notional = ledger["index_at_entry"]
    summary = {
        "weeks": len(FRIDAYS), "weeks_traded": len(ledger), "weeks_without_a_usable_trade": len(unusable), "unusable": unusable,
        "mean_implied_vol": float(ledger["implied_vol"].mean()), "mean_realised_vol": float(ledger["realised_vol"].mean()),
        "share_of_weeks_realised_below_implied": float((ledger["realised_vol"] < ledger["implied_vol"]).mean()),
        "mean_premium_pct_of_index": float(ledger["premium_pct_of_index"].mean()),
        "short_straddle": {"gross_usd": float(ledger["short_gross"].sum()), "net_usd": float(ledger["short_net"].sum()), "weeks_profitable_net": int((ledger["short_net"] > 0).sum()),
                           "mean_weekly_net_pct_of_notional": float((ledger["short_net"] / notional).mean()),
                           "std_weekly_net_pct_of_notional": float((ledger["short_net"] / notional).std()),
                           "worst_week_net_pct_of_notional": float((ledger["short_net"] / notional).min())},
        "long_straddle": {"net_usd": float(ledger["long_net"].sum()), "weeks_profitable_net": int((ledger["long_net"] > 0).sum()),
                          "mean_weekly_net_pct_of_notional": float((ledger["long_net"] / notional).mean())},
        "costs_usd": {"trade_fees": float(ledger["trade_fees"].sum()), "delivery_fees": float(ledger["delivery_fees"].sum()), "assumed_spread": float(ledger["assumed_spread"].sum())},
        "units": "USD per straddle on 1 BTC of notional (one call + one put), one straddle per week, no compounding",
        "method": "ledger computed directly, no engine; entry = first real trade of each leg after Friday 12:00 UTC, treated as a mid and charged the "
                  "adapter's assumed half-spread; settlement = max(0, +/-(delivery - strike)) at the published delivery price",
    }
    return {**summary, "ledger": rows}


def main() -> dict:
    lab = Lab()
    basis, carry = basis_and_carry(lab)
    straddles = weekly_straddles(lab)
    return {
        "market": "crypto_future, crypto_perp, crypto_option", "engines": [carry.engine], "fidelity": carry.fidelity, "window": [START, END],
        "engine_note": "the vector engine ran the cash-and-carry (a) only; the option ledger (b) is a direct calculation",
        "n_trades": carry.n_trades, "metrics": carry.metrics, "costs": carry.costs, "basis": basis, "weekly_atm_straddles": straddles,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
