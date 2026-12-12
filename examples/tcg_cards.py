"""Reproducible example — a basket of well-known trading cards and sealed boxes, 2024-02 to 2026-10, monthly.

Data: 33 month-end snapshots of TCGplayer's price guide (one TCGCSV archive per month, 2-4 MB each, downloaded once
and cached per day) for 15 curated products: Magic and Pokemon singles, sealed booster boxes and Elite Trainer Boxes,
two Yu-Gi-Oh! products. A monthly bar here is ONE observation (the month's last archive), and the price is
TCGplayer's "market price" — an average of recent sales, not something you can sell at.

Three studies, each net of the real fee schedule and against a frictionless version:
  1. buy-and-hold of the whole basket, and of the sealed products alone (bar engine, through `Lab`);
  2. 3-month momentum: each month hold, at equal weight, the products whose price rose over the previous three
     months (bar engine, weights lagged one bar: decided on month-end t, traded at month-end t+1). Not tuned;
  3. a direct ledger of the simplest real trade: buy ONE of each product at the first month-end, sell it at the
     last, by listing on TCGplayer (published seller fees + shipping) or by selling to a dealer's buylist (measured
     Card Kingdom bid for the Magic singles, an assumed 60 % of market elsewhere).
Round-trip costs are 20-40 % of the price, more for cheap cards; the numbers below show that.

HINDSIGHT WARNING: the 15 products were picked in 2026 because they are well known NOW. That is survivorship
selection, so the basket's price appreciation is a description of what happened to these items, not evidence that
buying famous cards pays. The study is about what the frictions do to any such return.

NOT MODELLED: sales tax, the weeks it takes to sell, condition and grading, returns and lost mail, and whether the
quantity implied by a 1,000,000 USD account could be bought at all (there is no volume data: capacity is unknown).

    python examples/tcg_cards.py
"""
import json

import pandas as pd

from mqlab import Lab
from mqlab.adapters.tcg_cards import ASSUMED_BUYLIST_RATIO, round_trip_cost_usd
from mqlab.costs import ZERO
from mqlab.engines import vector

WINDOW = dict(start="2024-02-01", end="2026-11-01", interval="1M")
MOMENTUM_MONTHS = 3
KEYS = ("total_return", "cagr", "sharpe", "max_drawdown", "annual_turnover")


def momentum_weights(closes: pd.DataFrame, months: int = MOMENTUM_MONTHS) -> pd.DataFrame:
    """Equal weight across the products whose trailing `months`-bar return is positive; cash otherwise."""
    up = (closes / closes.shift(months) - 1.0) > 0
    return up.div(up.sum(axis=1).clip(lower=1), axis=0).astype(float)


def ledger(lab: Lab, instruments: list[str], closes: pd.DataFrame) -> dict:
    """Buy one of each at its first month-end price, sell at its last: frictionless, via TCGplayer, via a buylist."""
    rows, totals = [], {"paid": 0.0, "frictionless": 0.0, "marketplace": 0.0, "buylist": 0.0}
    for instrument_id in instruments:
        inst = lab.instrument(instrument_id)
        series = closes[instrument_id].dropna()
        buy, sell = float(series.iloc[0]), float(series.iloc[-1])
        sealed, ratio = bool(inst.meta["sealed"]), inst.meta.get("buylist_ratio_measured")
        entry_shipping = round_trip_cost_usd(buy, sealed, ratio)["ship_in"]
        exits = round_trip_cost_usd(sell, sealed, ratio)         # exit fees are charged on the SALE price
        exit_marketplace, exit_buylist = exits["exit_marketplace"], exits["exit_buylist"]
        paid = buy + entry_shipping
        net = {"frictionless": sell - buy, "marketplace": sell - exit_marketplace - paid, "buylist": sell - exit_buylist - paid}
        rows.append({"instrument": instrument_id, "name": inst.name, "sealed": sealed, "bought": series.index[0].date().isoformat(), "buy": buy,
                     "sold": series.index[-1].date().isoformat(), "sell": sell, "price_return": sell / buy - 1,
                     "net_return_marketplace": net["marketplace"] / paid, "net_return_buylist": net["buylist"] / paid,
                     "round_trip_cost_frac_marketplace": (entry_shipping + exit_marketplace) / sell,
                     "round_trip_cost_frac_buylist": (entry_shipping + exit_buylist) / sell,
                     "buylist_ratio": ratio or ASSUMED_BUYLIST_RATIO, "buylist_ratio_is_measured": ratio is not None})
        totals["paid"] += paid
        for k in ("frictionless", "marketplace", "buylist"):
            totals[k] += net[k]
    return {"per_product": rows, "basket": {"paid_usd": totals["paid"], "frictionless_return": totals["frictionless"] / totals["paid"],
                                            "net_return_marketplace_exit": totals["marketplace"] / totals["paid"],
                                            "net_return_buylist_exit": totals["buylist"] / totals["paid"]}}


def main() -> dict:
    lab = Lab()
    adapter = lab.adapter("tcg_cards")
    instruments = [i.id for i in adapter.list_instruments()]
    sealed = [i.id for i in adapter.list_instruments() if i.meta["sealed"]]
    hold = lab.backtest("buy_and_hold", instruments, **WINDOW)
    hold_free = lab.backtest("buy_and_hold", instruments, costs=ZERO, liquidity=False, **WINDOW)
    hold_sealed = lab.backtest("buy_and_hold", sealed, **WINDOW)
    hold_sealed_free = lab.backtest("buy_and_hold", sealed, costs=ZERO, liquidity=False, **WINDOW)

    closes = lab.panel(instruments, **WINDOW)
    models = {i: adapter.cost_model(lab.instrument(i)) for i in instruments}
    weights = momentum_weights(closes)
    momentum = vector.run_weights(closes, weights, models, periods_per_year=12.0, lag=1, meta={"strategy": f"{MOMENTUM_MONTHS}-month momentum, long or cash"})
    momentum_free = vector.run_weights(closes, weights, ZERO, periods_per_year=12.0, lag=1)
    examples = {f"{'sealed box' if s else 'single'} at {p:g} USD": {k: round(round_trip_cost_usd(p, s)[k] / p, 4) for k in ("marketplace", "buylist", "cheapest")}
                for p, s in ((2.0, False), (40.0, False), (100.0, False), (1000.0, False), (150.0, True), (500.0, True))}
    return {
        "market": "collectible", "engines": [momentum.engine], "fidelity": momentum.fidelity, "instruments": instruments, "window": WINDOW,
        "snapshots": int(len(closes)), "label": "indicative listing-derived prices, one month-end snapshot per bar, no volume: capacity unknown; "
                                                "the basket was chosen with hindsight (products famous in 2026)",
        "n_trades": momentum.n_trades, "metrics": momentum.metrics, "costs": momentum.costs,
        "comparison": {
            "momentum_3m_net": {k: momentum.metrics[k] for k in KEYS}, "momentum_3m_frictionless": {k: momentum_free.metrics[k] for k in KEYS},
            "buy_and_hold_basket_net_of_entry_costs": {k: hold.metrics[k] for k in KEYS},
            "buy_and_hold_basket_frictionless": {k: hold_free.metrics[k] for k in KEYS},
            "buy_and_hold_sealed_net_of_entry_costs": {k: hold_sealed.metrics[k] for k in KEYS},
            "buy_and_hold_sealed_frictionless": {k: hold_sealed_free.metrics[k] for k in KEYS},
        },
        "costs_paid": {"momentum_3m": momentum.costs, "buy_and_hold_basket": hold.costs},
        "note_on_buy_and_hold": "the bar engine charges half the round-trip cost per side, so a position that is never sold has paid only the "
                                "entry half; the ledger below shows what selling at the end really nets",
        "buy_one_of_each_and_sell_at_the_end": ledger(lab, instruments, closes),
        "round_trip_cost_as_fraction_of_price": examples,
        "cost_model": models[instruments[0]].describe(),
        "data": [{k: m.get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")} for m in closes.attrs.get("manifests", [])],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
