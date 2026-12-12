"""Event-contract engine: bets that are entered at a quoted price and held until the event settles.

This is the natural simulator for markets whose instruments resolve to a known payoff — prediction-market
contracts, betting-exchange selections, sportsbook odds — where the question is "was this price wrong?" rather
than "where will the price go next?". Each row of `bets` is one opportunity the strategy chose to take:

    entry_ts   when the bet is placed (UTC)
    settle_ts  when it resolves and the stake is released (UTC)
    price      cost of one unit that pays 1.0 if the outcome happens, in (0, 1). Decimal odds O -> price = 1 / O.
    side       +1 = back / buy YES (risk `price`, win `1 - price` per unit); -1 = lay / sell (risk `1 - price`, win `price`)
    payoff     settlement value of one unit in [0, 1]: 1.0 if it happened, 0.0 if not; set it equal to `price` for a void/refund
    p_model    (optional) the strategy's own probability, used by Kelly sizing
    max_stake  (optional) the most that could really be staked at that price (available liquidity or a book limit)
    market_id  (optional) bets sharing a market_id are netted before commission on winnings is charged, as betting
               exchanges do (commission is on a market's NET profit, taken when its last open bet settles)

Mechanics modelled: the stake is LOCKED from entry to settlement (capital is finite and concurrent bets compete
for it); venue fees on entry via the `CostModel` (including formula fees such as Kalshi's); half-spread and
slippage as a worse entry price; commission on net winnings (`profit_fee_frac`, e.g. Betfair); per-bet liquidity
caps. NOT modelled: partial matching through the book, in-play price moves, early exit, bookmaker account
limits. Fidelity tier: "settlement" — one observed entry price and the real outcome.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from mqlab.costs import CostModel
from mqlab.engines.base import BacktestResult
from mqlab.metrics import summarize

REQUIRED = ("entry_ts", "settle_ts", "price", "side", "payoff")


def kelly_fraction(price: float, p_model: float, side: int) -> float:
    """Full-Kelly fraction of bankroll to RISK on a binary contract bought (side=+1) or sold (side=-1) at `price`."""
    if side > 0:
        return max((p_model - price) / (1.0 - price), 0.0)
    return max((price - p_model) / price, 0.0)


def run_bets(bets: pd.DataFrame, costs: CostModel | Mapping[str, CostModel], *, capital: float = 10_000.0, sizing: str = "flat",
             stake_frac: float = 0.01, kelly_mult: float = 0.25, max_stake_frac: float = 0.05, meta: dict | None = None) -> BacktestResult:
    """Simulate a bankroll through a sequence of settled bets.

    sizing="flat": risk `stake_frac` of the current bankroll on every bet.
    sizing="kelly": risk `kelly_mult` x full Kelly (needs `p_model`), capped at `max_stake_frac` of the bankroll.
    `costs` is one model, or a mapping keyed by the bets' `venue` column.
    """
    missing = [c for c in REQUIRED if c not in bets.columns]
    if missing:
        raise ValueError(f"bets is missing columns {missing}")
    if sizing not in ("flat", "kelly"):
        raise ValueError("sizing must be 'flat' or 'kelly'")
    if sizing == "kelly" and "p_model" not in bets.columns:
        raise ValueError("kelly sizing needs a p_model column")
    b = bets.copy()
    b["entry_ts"], b["settle_ts"] = pd.to_datetime(b["entry_ts"], utc=True), pd.to_datetime(b["settle_ts"], utc=True)
    bad = (b["price"] <= 0) | (b["price"] >= 1) | (b["payoff"] < 0) | (b["payoff"] > 1) | (b["settle_ts"] < b["entry_ts"]) | ~b["side"].isin([1, -1])
    if bad.any():
        raise ValueError(f"{int(bad.sum())} bets have a price outside (0,1), a payoff outside [0,1], a side other than +1/-1, or settle before entry")
    b = b.sort_values(["entry_ts", "settle_ts"], kind="stable").reset_index(drop=True)

    cash, locked = float(capital), 0.0
    open_bets: list[tuple[pd.Timestamp, int]] = []          # (settle_ts, row) kept sorted by settle time
    records: list[dict] = []
    curve: list[tuple[pd.Timestamp, float]] = []
    totals = {"fees": 0.0, "spread_slippage_impact": 0.0, "profit_commission": 0.0}
    skipped = {"no_cash": 0, "no_edge": 0}
    state: dict[int, dict] = {}
    market_open: dict[object, int] = {}      # bets still open per market
    market_gross: dict[object, float] = {}   # running gross profit per market, netted before commission

    def settle(until: pd.Timestamp) -> None:
        nonlocal cash, locked
        while open_bets and open_bets[0][0] <= until:
            when, row = open_bets.pop(0)
            s = state.pop(row)
            value = s["units"] * (s["payoff"] if s["side"] > 0 else 1.0 - s["payoff"])   # what the locked stake turns into
            gross = value - s["risk"]
            key = s["market"]
            market_gross[key] = market_gross.get(key, 0.0) + gross
            market_open[key] -= 1
            commission = 0.0
            if market_open[key] == 0:                 # the market is finished: commission on its net winnings, if any
                commission = s["model"].profit_fee_frac * max(market_gross.pop(key), 0.0)
                del market_open[key]
            cash += value - commission
            locked -= s["risk"]
            totals["profit_commission"] += commission
            records.append({**s["record"], "settle_ts": when, "pnl": gross - commission - s["fee"], "commission": commission})
            curve.append((when, cash + locked))

    for row in b.itertuples(index=True):
        settle(row.entry_ts)
        model = costs if isinstance(costs, CostModel) else costs[row.venue]
        slip = model.execution_frac(price=float(row.price))
        fill = min(row.price * (1.0 + slip), 0.999999) if row.side > 0 else max(row.price * (1.0 - slip), 1e-6)   # crossing makes the price worse
        bankroll = cash + locked
        if sizing == "kelly":
            fraction = min(kelly_mult * kelly_fraction(fill, float(row.p_model), int(row.side)), max_stake_frac)
            if fraction <= 0:
                skipped["no_edge"] += 1
                continue
        else:
            fraction = stake_frac
        risk = fraction * bankroll
        limit = getattr(row, "max_stake", np.nan)
        if limit == limit:  # not NaN
            risk = min(risk, float(limit))
        risk_per_unit = fill if row.side > 0 else 1.0 - fill
        units = risk / risk_per_unit
        fee = model.fee(fill, units)
        if risk <= 0 or risk + fee > cash + 1e-12:
            skipped["no_cash"] += 1                    # capital is tied up in open bets: the opportunity is missed, not borrowed for
            continue
        ideal_risk_per_unit = row.price if row.side > 0 else 1.0 - row.price
        totals["fees"] += fee
        totals["spread_slippage_impact"] += units * (risk_per_unit - ideal_risk_per_unit)
        cash -= risk + fee
        locked += risk
        market = getattr(row, "market_id", None)
        market = ("bet", row.Index) if market is None or market != market else ("market", market)   # no market_id: each bet stands alone
        market_open[market] = market_open.get(market, 0) + 1
        state[row.Index] = {"units": units, "risk": risk, "side": int(row.side), "payoff": float(row.payoff), "fee": fee, "model": model, "market": market,
                            "record": {"entry_ts": row.entry_ts, "event_id": getattr(row, "event_id", row.Index), "side": int(row.side),
                                       "price": float(row.price), "fill": fill, "risk": risk, "units": units, "fee": fee, "payoff": float(row.payoff)}}
        open_bets.append((row.settle_ts, row.Index))
        open_bets.sort(key=lambda x: x[0])
        curve.append((row.entry_ts, cash + locked))
    settle(b["settle_ts"].max())

    trades = pd.DataFrame(records)
    if not curve:
        idx = pd.DatetimeIndex([], tz="UTC", name="ts")
        return BacktestResult("event", "settlement", pd.Series(dtype=float, index=idx), pd.Series(dtype=float, index=idx), {"n_periods": 0, "n_bets": 0},
                              totals, 0, trades=trades, meta={"skipped": skipped, **(meta or {})})
    points = pd.Series([v for _, v in curve], index=pd.DatetimeIndex([t for t, _ in curve], name="ts"))
    start = b["entry_ts"].min().floor("D") - pd.Timedelta(days=1)
    daily = pd.concat([pd.Series([float(capital)], index=pd.DatetimeIndex([start], name="ts")), points.groupby(level=0).last()])
    daily = daily.resample("1D").last().ffill()
    returns = daily.pct_change().fillna(0.0)
    metrics = summarize(returns.iloc[1:], 365.0)
    wins = trades["pnl"] > 0
    staked = float(trades["risk"].sum())
    metrics.update({
        "n_bets": int(len(trades)), "bet_win_rate": float(wins.mean()), "total_staked": staked,
        "roi_on_stakes": float(trades["pnl"].sum() / staked) if staked else 0.0,          # the betting world's yield: profit / turnover
        "avg_price": float(trades["price"].mean()), "final_bankroll": float(daily.iloc[-1]),
        "skipped_no_cash": skipped["no_cash"], "skipped_no_edge": skipped["no_edge"]})
    return BacktestResult(engine="event", fidelity="settlement", equity=daily.rename("equity"), returns=returns.rename("returns"), metrics=metrics,
                          costs=totals, n_trades=int(len(trades)), trades=trades,
                          meta={"capital": capital, "sizing": sizing, "stake_frac": stake_frac, "kelly_mult": kelly_mult, "max_stake_frac": max_stake_frac,
                                "periods_per_year": 365.0, "equity_marking": "open bets are carried at cost until they settle", **(meta or {})})
