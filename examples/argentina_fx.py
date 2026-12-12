"""Reproducible example — the Argentine "brecha" (parallel premium over the official dollar), 2011-01-03 to 2026-10-30.

Three things, all on real daily buy/sell quotes, with the dealer's spread charged from the data and never assumed:

  1. THE BRECHA THROUGH TIME: blue mid / official mid - 1, by year, over the full history (and against the wholesale
     rate, which has cent precision). CAVEAT: before about 2018 both sources publish blue and official rounded to
     whole pesos with buy = sell, so early brecha figures are coarse (a 7-25 % grid on each leg).
  2. THE COST OF A ROUND TRIP: buy a dollar at the ask and sell it at the bid the same day, 1 - bid / ask, by year
     and by rate, on two-sided quotes only (a day with buy = sell says nothing about cost and is not counted).
  3. DOES THE PREMIUM MEAN-REVERT AFTER SPIKES?  From 2019-01-01 — the first calendar year in which the blue quote is
     two-sided on at least 99 % of days; a choice made from data quality, not from results. A "spike" is a day whose
     brecha is more than 2 standard deviations above its own trailing 250-day mean (both computed through that day).
       a. Event study (a direct calculation): the change in the brecha over the next 20 quote days after a spike,
          against the same change after every day.
       b. The piece someone confined to the blue market could trade, through `mqlab.engines.spread.run_spread`:
          the day AFTER a spike sell USD 10,000 at the blue BID, hold pesos for 20 quote days, buy dollars back at
          the blue ASK. Per dollar sold: entry = 1.0 dollar given up, settle = bid_entry / ask_exit dollars got
          back. The real bid and ask are in those prices, so the engine's own spread is set to zero to avoid charging
          it twice; the spread paid is reported as the difference from the same trades at mid quotes. Trades do not
          overlap, and a trade is taken only if both quotes are two-sided.
     NOT MODELLED: pesos held for those 20 days earn nothing here, though Argentine peso deposit rates were very high
     (and inflation higher); size, counterparty risk and the legality of the blue market; taxes. This is a study of
     quotes collected by aggregator sites, not a strategy anyone could run at scale.

Parameters (2 sigma, 250 days, 20 days, USD 10,000 a trade on a USD 100,000 account) are fixed in advance; nothing was tuned.

    python examples/argentina_fx.py
"""
import json

import numpy as np
import pandas as pd

from mqlab import adapters
from mqlab.engines.spread import run_spread

WINDOW = dict(start="2011-01-01", end="2026-11-01", interval="1d")
STUDY_START = "2019-01-01"      # first calendar year with a two-sided blue quote on >= 99 % of days
LOOKBACK, SIGMAS, HOLD = 250, 2.0, 20
NOTIONAL = 10_000.0             # USD per trade
CAPITAL = 100_000.0             # USD; a tenth is deployed per trade so the additive account cannot be exhausted (only scales percentages)


def brecha(blue: pd.DataFrame, official: pd.DataFrame) -> pd.Series:
    """Parallel premium over the official rate on days both have a quote: blue mid / official mid - 1."""
    both = pd.DataFrame({"blue": blue["mid"], "official": official["mid"]}).dropna()
    return (both["blue"] / both["official"] - 1.0).rename("brecha")


def spike_signal(premium: pd.Series, lookback: int = LOOKBACK, sigmas: float = SIGMAS) -> pd.Series:
    """True on days whose premium is more than `sigmas` trailing standard deviations above its trailing mean.
    Row t uses rows up to and including t only."""
    rolling = premium.rolling(lookback, min_periods=lookback)
    return (premium > rolling.mean() + sigmas * rolling.std(ddof=1)).rename("spike")


def trades_after(signal: pd.Series, quotes: pd.DataFrame, hold: int = HOLD) -> pd.DataFrame:
    """One row per trade, indexed by ENTRY date: the signal of day t is acted on at the next quote row (t+1) and
    closed `hold` rows later. No overlap. Both rows must be two-sided, otherwise the signal is skipped."""
    rows, position, free_from = [], {d: i for i, d in enumerate(quotes.index)}, 0
    for day in signal.index[signal.to_numpy(dtype=bool)]:
        i = position.get(day)
        if i is None or i + 1 < free_from or i + 1 + hold >= len(quotes):
            continue
        entry, exit_ = quotes.iloc[i + 1], quotes.iloc[i + 1 + hold]
        if not (entry["two_sided"] and exit_["two_sided"]):
            continue
        rows.append({"ts": quotes.index[i + 1], "signal_date": day, "exit_date": quotes.index[i + 1 + hold], "bid_entry": entry["bid"], "ask_exit": exit_["ask"],
                     "mid_entry": entry["mid"], "mid_exit": exit_["mid"]})
        free_from = i + 1 + hold
    return pd.DataFrame(rows).set_index("ts") if rows else pd.DataFrame(columns=["signal_date", "exit_date", "bid_entry", "ask_exit", "mid_entry", "mid_exit"])


def run_trades(trades: pd.DataFrame, costs, at_mid: bool = False):
    """Sell `NOTIONAL` dollars, buy back later: dollars returned per dollar sold = entry price received / exit price paid."""
    got_back = (trades["mid_entry"] / trades["mid_exit"]) if at_mid else (trades["bid_entry"] / trades["ask_exit"])
    one = pd.Series(1.0, index=trades.index)
    return run_spread(one, got_back.astype(float), one * NOTIONAL, costs, capital=CAPITAL, periods_per_year=245.0 / HOLD,
                      meta={"trade": "sell USD at the blue bid the day after a brecha spike, buy back at the ask 20 quote days later", "at_mid": at_mid})


def _by_year(series: pd.Series, how: str) -> dict:
    return {int(y): round(float(v), 4) for y, v in getattr(series.groupby(series.index.year), how)().items()}


def main() -> dict:
    adapter = adapters.get("argentina_fx")
    names = {"official": "USDARS_OFFICIAL", "blue": "USDARS_BLUE", "ccl": "USDARS_CCL", "mep": "USDARS_MEP", "wholesale": "USDARS_WHOLESALE",
             "blue_second_source": "USDARS_BLUE_BLUELYTICS"}
    q = {k: adapter.history(s, "quotes", **WINDOW) for k, s in names.items()}
    blue = q["blue"]
    premium, premium_wholesale = brecha(blue, q["official"]), brecha(blue, q["wholesale"])

    # ---- 2: the round trip, from two-sided quotes only ------------------------------------------------------
    round_trip = {}
    for key in ("blue", "official", "ccl", "mep"):
        two = q[key][q[key]["two_sided"]]
        round_trip[key] = {"first_two_sided_quote": str(two.index[0].date()), "mean_cost_pct_by_year": _by_year((1.0 - two["bid"] / two["ask"]) * 100.0, "mean"),
                           "share_of_days_two_sided_by_year": _by_year(q[key]["two_sided"].astype(float), "mean")}

    # ---- 3a: event study --------------------------------------------------------------------------------------
    signal = spike_signal(premium)                                  # trailing statistics use the whole history before each day
    study = premium.loc[STUDY_START:]
    spikes = signal.loc[STUDY_START:]
    forward = (premium.shift(-HOLD) - premium).loc[STUDY_START:].dropna() * 100.0          # change over the NEXT 20 rows, percentage points
    after_spike = forward[spikes.reindex(forward.index).to_numpy(dtype=bool)]

    # ---- 3b: the blue-only trade through the spread engine ----------------------------------------------------
    quotes = blue.loc[STUDY_START:]
    model = adapter.cost_model(adapter.instrument("USDARS_BLUE"))
    in_quotes = model.with_(half_spread_bps=0.0, notes="Spread charged through each day's real bid and ask (sell at bid, buy at ask); the engine's own "
                                                       "half-spread is zero so it is not charged twice. " + model.notes)
    trades = trades_after(spikes, quotes)
    net, at_mid = run_trades(trades, in_quotes), run_trades(trades, in_quotes, at_mid=True)
    every = pd.Series(False, index=quotes.index)
    every.iloc[::HOLD] = True                                       # the same trade started every 20 rows whatever the brecha: the baseline
    baseline = run_trades(trades_after(every, quotes), in_quotes)
    spread_paid = at_mid.metrics["total_pnl"] - net.metrics["total_pnl"]

    # ---- the second source --------------------------------------------------------------------------------------
    pair = pd.DataFrame({"a": blue["mid"], "b": q["blue_second_source"]["mid"]}).dropna()
    gap = (pair["a"] / pair["b"] - 1.0).abs()
    recent = gap.loc["2023-01-01":]
    peak = premium.idxmax()
    premium_second = brecha(q["blue_second_source"], q["official"])
    peak_second = premium_second.idxmax()
    per_trade = lambda r: round(r.metrics["total_pnl"] / max(r.n_trades, 1) / NOTIONAL * 100.0, 3)
    return {
        "market": "fx", "engines": [net.engine], "fidelity": "quotes", "window": WINDOW, "study_start": STUDY_START,
        "what_this_is": "a study of aggregator-collected dealer quotes in a restricted, partly informal market; the bid/ask spread is charged from the data",
        "n_trades": net.n_trades, "metrics": net.metrics,
        "costs": {**net.costs, "bid_ask_spread_paid_through_real_quotes_usd": round(spread_paid, 2)},
        "brecha": {
            "days": int(len(premium)), "mean_by_year": _by_year(premium, "mean"), "max_by_year": _by_year(premium, "max"),
            "mean_by_year_vs_wholesale": _by_year(premium_wholesale, "mean"),
            "peak": {"date": str(peak.date()), "brecha": round(float(premium[peak]), 4), "blue_mid": float(blue.at[peak, "mid"]), "official_mid": float(q["official"].at[peak, "mid"])},
            "peak_with_blue_from_second_source": {"date": str(peak_second.date()), "brecha": round(float(premium_second[peak_second]), 4),
                                                  "note": "the sources disagree by 15-32 % on 2023-10-19 and 2023-10-20, days of a thin, disorderly market before the election"},
            "latest": {"date": str(premium.index[-1].date()), "brecha": round(float(premium.iloc[-1]), 4)},
            "caveat": "2011-2017 figures come from quotes rounded to whole pesos with buy = sell; treat them as coarse"},
        "round_trip_cost": round_trip,
        "mean_reversion_after_spikes": {
            "rule": f"brecha > trailing {LOOKBACK}-day mean + {SIGMAS} sd; horizon {HOLD} quote days; from {STUDY_START}",
            "days_in_study": int(len(study)), "spike_days": int(spikes.sum()),
            "change_in_brecha_next_20_days_pp": {"after_spike_mean": round(float(after_spike.mean()), 2), "after_spike_median": round(float(after_spike.median()), 2),
                                                 "after_spike_share_falling": round(float((after_spike < 0).mean()), 3), "all_days_mean": round(float(forward.mean()), 2),
                                                 "all_days_share_falling": round(float((forward < 0).mean()), 3), "n_after_spike": int(len(after_spike))},
            "trade_sell_usd_after_spike_buy_back_20_days_later": {
                "trades": net.n_trades, "net_usd_at_real_bid_ask": round(net.metrics["total_pnl"], 2), "usd_at_mid_quotes_NO_SPREAD": round(at_mid.metrics["total_pnl"], 2),
                "spread_paid_usd": round(spread_paid, 2), "mean_net_pct_per_trade": per_trade(net), "mean_pct_per_trade_at_mid": per_trade(at_mid),
                "win_rate": round(net.metrics["period_win_rate"], 3), "worst_trade_usd": round(net.metrics["worst_period_pnl"], 2),
                "entries": [str(d.date()) for d in trades.index]},
            "baseline_same_trade_every_20_days": {"trades": baseline.n_trades, "net_usd_at_real_bid_ask": round(baseline.metrics["total_pnl"], 2),
                                                  "mean_net_pct_per_trade": per_trade(baseline), "win_rate": round(baseline.metrics["period_win_rate"], 3)},
            "reading": "spike days cluster into a few episodes, so these are overlapping samples, not independent observations; no significance is claimed",
            "not_modelled": "interest on the pesos held, inflation, size, counterparty and legal risk, taxes"},
        "source_agreement_on_blue_mid": {
            "overlapping_days": int(len(pair)), "share_identical_2011_2022": round(float((gap.loc[:"2022-12-31"] == 0).mean()), 4),
            "since_2023": {"days": int(len(recent)), "share_identical": round(float((recent == 0).mean()), 3), "median_abs_gap": round(float(recent.median()), 5),
                           "p95_abs_gap": round(float(recent.quantile(0.95)), 4), "share_within_3pct": round(float((recent < 0.03).mean()), 4),
                           "largest_gaps": {str(d.date()): round(float(v), 4) for d, v in recent.nlargest(3).items()}},
            "note": "identical for 2011-2022, so the two sources are independent evidence only from 2023"},
        "cost_model": model.describe(),
        "data": [{k: f.attrs["manifest"].get(k) for k in ("symbol", "rows", "first_ts", "last_ts", "sha256", "fetched_at")} for f in q.values()],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
