"""Reproducible example — renting Bitcoin hashpower on NiceHash and mining with it, 2019-08 to 2026-10.

The trade for one UTC day: buy 1 PH/s on a NiceHash SHA-256 order book at that day's average price (entry), point
it at an FPPS pool, and receive that day's expected mining revenue per PH/s less the pool fee (settle). Both legs
are quoted in BTC by their sources and converted with the same Binance BTCUSDT daily close, so the USD spread is
not distorted by using two different exchange rates.

    profit per PH/s-day = hashprice x (1 - pool fee) - marketplace price x (1 + 3 % NiceHash fee) - order fee - slippage

Rule (fixed in advance, not tuned): buy on day D only if the NET spread of day D-1 was positive (information
that exists before D starts), 10 PH/s per book, capped at 5 % of the hashrate that book sold on D-1.
Compared with buying every day, and with the same rule at zero cost and zero pool fee.

NOT MODELLED: block-finding luck (an FPPS pool pays expected value; PPLNS/solo miners see large variance), the
buyer's own fill versus the day's average price, order-book depth, stale shares, minimum order sizes, and the
time value of prepaying in BTC. NiceHash needs a verified account. This is research on published daily averages.

    python examples/hashpower.py
"""
import json

import pandas as pd

from mqlab import Lab
from mqlab.adapters.hashpower import POOL_FEE_FRAC
from mqlab.costs import ZERO
from mqlab.engines.spread import run_spread

BOOKS = ["NH_SHA256", "NH_SHA256ASICBOOST"]
WINDOW = dict(start="2019-08-01", end="2026-11-01", interval="1d")
ORDER_PH, MAX_SHARE_OF_BOOK = 10.0, 0.05
CAPITAL = 1_000_000.0


def legs(lab: Lab, pool_fee: float = POOL_FEE_FRAC) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict]]:
    """Entry (marketplace price), settle (mining revenue after the pool fee) and sold hashrate, USD per PH/s-day, one column per book."""
    reference = lab.history("hashpower:HASHPRICE", "bars", **WINDOW)
    entry, settle, volume, manifests = {}, {}, {}, [reference.attrs.get("manifest", {})]
    for book in BOOKS:
        bars = lab.history(f"hashpower:{book}", "bars", **WINDOW)
        manifests.append(bars.attrs.get("manifest", {}))
        entry[book] = bars["close"]
        settle[book] = reference["price_btc"].reindex(bars.index) * bars["btc_usd"] * (1.0 - pool_fee)
        volume[book] = bars["volume"]
    return pd.DataFrame(entry), pd.DataFrame(settle), pd.DataFrame(volume), manifests


def quantities(entry: pd.DataFrame, settle: pd.DataFrame, volume: pd.DataFrame, buyer_cost_frac: float) -> pd.DataFrame:
    """PH/s bought per book per day, decided from the previous day only: yesterday's net spread > 0, sized to
    min(ORDER_PH, 5 % of yesterday's sold hashrate). Row D never looks at day D."""
    net_spread = settle - entry * (1.0 + buyer_cost_frac)
    size = (volume * MAX_SHARE_OF_BOOK).clip(upper=ORDER_PH)
    return size.where(net_spread > 0, 0.0).shift(1).fillna(0.0)


def headline(result) -> dict:
    pnl = result.equity.diff()
    pnl.iloc[0] = result.equity.iloc[0] - CAPITAL
    m = result.metrics
    return {"total_pnl_usd": m["total_pnl"], "gross_pnl_usd": m["gross_pnl"], "ph_days_bought": m["units_traded"],
            "pnl_per_ph_day_usd": m["pnl_per_unit"], "day_win_rate": m["period_win_rate"], "worst_day_pnl_usd": m["worst_period_pnl"],
            "worst_day_utc": pnl.idxmin().isoformat(), "fees_usd": result.costs["fees"], "slippage_usd": result.costs["spread_slippage_impact"],
            "n_book_days": result.n_trades}


def main() -> dict:
    lab = Lab()
    adapter = lab.adapter("hashpower")
    costs = {book: adapter.cost_model(lab.instrument(f"hashpower:{book}")) for book in BOOKS}
    buyer_cost_frac = costs[BOOKS[0]].fee_bps / 1e4 + costs[BOOKS[0]].slippage_bps / 1e4
    entry, settle, volume, manifests = legs(lab)
    quantity = quantities(entry, settle, volume, buyer_cost_frac)
    run = lambda e, s, q, c: run_spread(e, s, q, c, capital=CAPITAL, periods_per_year=365.0)   # noqa: E731
    rule = run(entry, settle, quantity, costs)
    always = run(entry, settle, (volume * MAX_SHARE_OF_BOOK).clip(upper=ORDER_PH).shift(1).fillna(0.0), costs)
    entry0, settle0, volume0, _ = legs(lab, pool_fee=0.0)
    frictionless = run(entry0, settle0, quantities(entry0, settle0, volume0, 0.0), ZERO)
    entry4, settle4, volume4, _ = legs(lab, pool_fee=0.04)
    rule_4pct = run(entry4, settle4, quantities(entry4, settle4, volume4, buyer_cost_frac), costs)
    gross_spread = (settle0 - entry0)
    return {
        "market": "other", "engines": [rule.engine], "fidelity": rule.fidelity, "instruments": [f"hashpower:{b}" for b in BOOKS], "window": WINDOW,
        "unit": "USD per PH/s per day", "pool_fee_frac": POOL_FEE_FRAC,
        "rule": f"buy min({ORDER_PH:g} PH/s, {MAX_SHARE_OF_BOOK:.0%} of yesterday's sold hashrate) on a book when yesterday's net spread was positive",
        "n_trades": rule.n_trades, "metrics": rule.metrics, "costs": rule.costs,
        "headline": headline(rule),
        "comparison": {"rule_net": headline(rule), "rule_frictionless_no_pool_fee": headline(frictionless),
                       "rule_net_pool_fee_4pct": headline(rule_4pct), "buy_every_day_net": headline(always)},
        "spread_before_any_fee_usd_per_ph_day": {b: {"mean": float(gross_spread[b].mean()), "median": float(gross_spread[b].median()),
                                                     "share_positive": float((gross_spread[b].dropna() > 0).mean()),
                                                     "median_price_over_hashprice": float((entry0[b] / settle0[b]).median())} for b in BOOKS},
        "cost_model": costs[BOOKS[0]].describe(),
        "not_modelled": "mining luck variance, own fill vs the daily average, order-book depth, minimum order size",
        "data": [{k: m.get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")} for m in manifests],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
