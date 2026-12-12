"""Pilot batch, 2026-12-03: eight day-trading ideas written by hand from published intraday findings, submitted through
the same gates as any other idea (open universe, novelty, sandbox, look-ahead check, judge).

    PYTHONPATH=src python research/pilot_ideas_2026_12_03.py [--llm SOURCE]

Each idea names the finding it rests on. A published effect is a prior, not a result: most were measured on other
samples, before costs, and several on single stocks rather than the ETFs or coins used here. The lab's verdict on
this data, after this venue's costs, is the result.

Timing convention used throughout: a weight decided on bar t is filled at the close of bar t+1 (the engine's one-bar
lag), so to hold from time T a rule must decide on the bar that CLOSES one bar before T.
"""
from __future__ import annotations

import json
import sys

HEAD = "import numpy as np\nimport pandas as pd\n\n"
NY = '''
def _session(prices):
    t = prices.index.tz_convert("America/New_York")
    day = np.asarray(t.date)
    minute = np.asarray(t.hour * 60 + t.minute)
    prev_close = prices.groupby(day).last().shift(1).reindex(day).set_axis(prices.index)     # yesterday's last regular-session price
    return day, minute, prev_close
'''
LATEST = '''
def _latest_stat_by_slot(returns, slot, n):
    """For every bar and every slot of the day: the t-statistic of that slot's return over its last n occurrences
    up to and including this bar. One column per slot, carried forward, so nothing later than the bar is used."""
    mean = returns.groupby(slot).transform(lambda s: s.rolling(n).mean())
    std = returns.groupby(slot).transform(lambda s: s.rolling(n).std())
    t = mean / (std / np.sqrt(n))
    wide = pd.DataFrame({s: t.where(slot == s) for s in np.unique(slot)}, index=returns.index)
    return wide.ffill()
'''

IDEAS = [
    {"title": "First half-hour predicts the last half-hour in index ETFs",
     "reason": "Gao, Han, Li and Zhou (2018, Journal of Financial Economics, 'Market intraday momentum') find that the S&P 500 ETF's return from the "
               "previous close to 10:00 predicts its return over the last half hour, in the same direction, attributed to late-informed traders and "
               "to institutions rebalancing near the close. Rule: at 15:30 take the sign of that first-half-hour return (if it exceeds a minimum "
               "size), hold to the 16:00 close, flat otherwise. Holding period 30 minutes. Falsified if the last half hour does not follow the "
               "opening move after spread and commission.",
     "universe": "alpaca/etfs_15m", "instruments": ["alpaca:SPY", "alpaca:QQQ", "alpaca:IWM"],
     "code": HEAD + 'PARAM_GRID = {"min_move_bps": [0, 10, 25]}\n' + NY + '''

def signal(prices, volumes, funding, params, features=None):
    day, minute, prev_close = _session(prices)
    at_ten = prices.where(pd.Series(minute == 585, index=prices.index), axis=0).groupby(day).ffill()     # the 09:45 bar closes at 10:00
    first = at_ten / prev_close - 1.0
    side = np.sign(first).where(first.abs() > params["min_move_bps"] / 1e4, 0.0).fillna(0.0)
    hold = pd.Series((minute == 900) | (minute == 915), index=prices.index)        # decided at 15:15, filled 15:30, flat by 16:00
    return side.where(hold, 0.0) / len(prices.columns)
'''},
    {"title": "Rest-of-day move continues into the close on large-move days (hedging-demand momentum)",
     "reason": "Baltussen, Da, Lammers and Martens (2021, Journal of Financial Economics, 'Hedging demand and market intraday momentum') show that "
               "the return from the previous close until the last half hour predicts the last half hour's return across futures markets, and tie it "
               "to option market-makers and leveraged ETFs having to trade in the direction of the day's move before the close. The effect should "
               "be strongest on large-move days, so the rule trades only when the move to 15:15 exceeds a threshold: follow it from 15:30 to 16:00. "
               "Distinct from the first-half-hour predictor: the signal is the whole day's move, and only big days trade. Falsified if large-move "
               "days show no continuation, or reversal, in the last half hour.",
     "universe": "alpaca/etfs_15m", "instruments": ["alpaca:SPY", "alpaca:QQQ", "alpaca:IWM"],
     "code": HEAD + 'PARAM_GRID = {"min_move_bps": [50, 100, 150]}\n' + NY + '''

def signal(prices, volumes, funding, params, features=None):
    day, minute, prev_close = _session(prices)
    move = (prices / prev_close - 1.0).where(pd.Series(minute == 900, index=prices.index), axis=0)       # the day so far, at 15:15
    side = np.sign(move).where(move.abs() > params["min_move_bps"] / 1e4, 0.0)
    side = side.groupby(day).ffill(limit=1).fillna(0.0)                              # carried over the 15:15 bar, then dropped
    hold = pd.Series((minute == 900) | (minute == 915), index=prices.index)
    return side.where(hold, 0.0) / len(prices.columns)
'''},
    {"title": "Fade the overnight gap during the trading day (overnight versus intraday tug of war)",
     "reason": "Lou, Polk and Skouras (2019, Journal of Financial Economics, 'A tug of war: overnight versus intraday expected returns') document "
               "that overnight and intraday returns are negatively related: what is bid up overnight tends to give back during the day, as different "
               "clienteles trade at the open and through the session. Rule: when an ETF opens more than a threshold away from the previous close, "
               "take the opposite side from 10:00 and close at 16:00; never hold overnight. Falsified if gaps continue rather than fade intraday.",
     "universe": "alpaca/etfs_15m", "instruments": ["alpaca:SPY", "alpaca:QQQ", "alpaca:IWM"],
     "code": HEAD + 'PARAM_GRID = {"min_gap_bps": [20, 40, 80]}\n' + NY + '''

def signal(prices, volumes, funding, params, features=None):
    if not features or "open" not in features:
        return prices * 0.0
    day, minute, prev_close = _session(prices)
    first_bar = pd.Series(minute == 570, index=prices.index)
    gap = (features["open"] / prev_close - 1.0).where(first_bar, axis=0).groupby(day).ffill()
    side = (-np.sign(gap)).where(gap.abs() > params["min_gap_bps"] / 1e4, 0.0).fillna(0.0)
    hold = pd.Series((minute >= 570) & (minute <= 915), index=prices.index)          # filled at 10:00, flat by 16:00
    return side.where(hold, 0.0) / len(prices.columns)
'''},
    {"title": "Same-time-of-day return periodicity in index ETFs",
     "reason": "Heston, Korajczyk and Sadka (2010, Journal of Finance, 'Intraday patterns in the cross-section of stock returns') find that a stock's "
               "return in a given half-hour interval is positively related to its return in the same interval on previous days, for weeks, "
               "consistent with investors who trade at the same time each day. Rule: for each 15-minute slot, compute the t-statistic of that slot's "
               "return over its last n days; hold the ETF through tomorrow's slot only when the t-statistic is beyond a high bar, so few slots "
               "trade. The opening two bars are excluded (they contain the overnight gap). Falsified if selected slots do not repeat after costs.",
     "universe": "alpaca/etfs_15m", "instruments": ["alpaca:SPY", "alpaca:QQQ", "alpaca:IWM"],
     "code": HEAD + 'PARAM_GRID = {"days": [20, 40], "t_bar": [2.5, 3.0]}\n' + LATEST + '''

def signal(prices, volumes, funding, params, features=None):
    t = prices.index.tz_convert("America/New_York")
    minute = np.asarray(t.hour * 60 + t.minute)
    target = minute + 30                                   # decided now, filled at the next close, earned over the bar after that
    out = {}
    for column in prices.columns:
        table = _latest_stat_by_slot(prices[column].pct_change(), minute, params["days"])
        picked = np.array([table.at[ts, slot] if slot in table.columns else np.nan for ts, slot in zip(prices.index, target)], dtype=float)
        usable = (target >= 600) & (target <= 945)          # not the opening half hour, and inside the session
        out[column] = np.where(usable & (np.abs(picked) > params["t_bar"]), np.sign(picked), 0.0)
    return pd.DataFrame(out, index=prices.index).fillna(0.0) / len(prices.columns)
'''},
    {"title": "Morning flight-to-quality continues in the afternoon: stock-bond rotation within the day",
     "reason": "Stock and Treasury returns are negatively correlated in risk-off episodes (Connolly, Stivers and Sun 2005, 'Stock market uncertainty "
               "and the stock-bond return relation'), and intraday momentum is stronger on high-volatility days (Gao et al. 2018). Rule: if by noon "
               "the equity ETF is down more than k times its trailing daily volatility while the Treasury ETF is up, be short equities and long "
               "Treasuries from 13:00 to 16:00; the mirror image on strong risk-on mornings. Market-neutral in dollars, flat overnight, trades only "
               "on unusual mornings. Falsified if such mornings mean-revert in the afternoon instead.",
     "universe": "alpaca/etfs_1h", "instruments": ["alpaca:SPY", "alpaca:TLT"],
     "code": HEAD + 'PARAM_GRID = {"k": [0.5, 1.0]}\n' + NY + '''

def signal(prices, volumes, funding, params, features=None):
    day, minute, prev_close = _session(prices)
    stock = next(c for c in prices.columns if c.endswith("SPY"))
    bond = next(c for c in prices.columns if c.endswith("TLT"))
    closes = prices.groupby(day).last()
    daily_vol = closes.pct_change().rolling(20).std().shift(1).reindex(day).set_axis(prices.index)       # known before today opens
    morning = (prices / prev_close - 1.0).where(pd.Series(minute == 660, index=prices.index), axis=0)     # the 11:00 bar closes at noon
    risk_off = (morning[stock] < -params["k"] * daily_vol[stock]) & (morning[bond] > 0)
    risk_on = (morning[stock] > params["k"] * daily_vol[stock]) & (morning[bond] < 0)
    side = pd.Series(np.where(risk_off, -1.0, np.where(risk_on, 1.0, np.nan)), index=prices.index)
    side = side.groupby(day).ffill(limit=2).fillna(0.0)                              # filled at 13:00, flat by 16:00
    hold = pd.Series((minute >= 660) & (minute <= 780), index=prices.index)
    side = side.where(hold, 0.0)
    return pd.DataFrame({stock: 0.5 * side, bond: -0.5 * side}, index=prices.index)[list(prices.columns)]
'''},
    {"title": "Bitcoin intraday time-series momentum: the first hour of the UTC day predicts the last",
     "reason": "Shen, Urquhart and Wang (2022, Financial Review, 'Bitcoin intraday time series momentum') report that bitcoin's first half-hour return "
               "of the day positively predicts its last half-hour return, as in equity index ETFs, and more strongly on volatile, high-volume days. "
               "Rule on hourly bars: take the sign of the 00:00-01:00 UTC return (if it exceeds a minimum size) and hold it over 23:00-24:00 UTC "
               "only. One hour held per day. Falsified if the last hour does not follow the first after the exchange's taker fee.",
     "universe": "binance_spot/btc_eth_1h", "instruments": ["binance_spot:BTCUSDT", "binance_spot:ETHUSDT"],
     "code": HEAD + '''PARAM_GRID = {"min_move_bps": [0, 30, 60]}


def signal(prices, volumes, funding, params, features=None):
    day = np.asarray(prices.index.date)
    hour = np.asarray(prices.index.hour)
    prev_close = prices.groupby(day).last().shift(1).reindex(day).set_axis(prices.index)
    first = (prices / prev_close - 1.0).where(pd.Series(hour == 0, index=prices.index), axis=0).groupby(day).ffill()
    side = np.sign(first).where(first.abs() > params["min_move_bps"] / 1e4, 0.0).fillna(0.0)
    hold = pd.Series(hour == 21, index=prices.index)                                 # decided at 22:00, filled 23:00, flat at 24:00
    return side.where(hold, 0.0) / len(prices.columns)
'''},
    {"title": "Hour-of-day seasonality in crypto majors, re-estimated as it goes",
     "reason": "Crypto trades around the clock but its participants do not: returns and volume cluster around the Asian, European and US sessions and "
               "funding times, and intraday periodicity of the Heston-Korajczyk-Sadka kind has been reported for bitcoin (for example Eross, "
               "McGroarty, Urquhart and Wolfe 2019, 'The intraday dynamics of bitcoin'). Rule: each hour, compute the t-statistic of the equal-weight "
               "basket's return in every hour-of-day over its last n days; hold the basket through an hour only when that hour's t-statistic is "
               "beyond a high bar (long if positive, short if negative). The estimate uses only earlier days, so the rule adapts if the pattern "
               "moves. Falsified if hours that were significant stop being so out of sample, which is what data-mined seasonality does.",
     "universe": "binance_spot/majors_1h", "instruments": ["binance_spot:BTCUSDT", "binance_spot:ETHUSDT", "binance_spot:SOLUSDT", "binance_spot:BNBUSDT", "binance_spot:XRPUSDT"],
     "code": HEAD + 'PARAM_GRID = {"days": [30, 60], "t_bar": [2.5, 3.0]}\n' + LATEST + '''

def signal(prices, volumes, funding, params, features=None):
    hour = np.asarray(prices.index.hour)
    basket = prices.pct_change().mean(axis=1)
    table = _latest_stat_by_slot(basket, hour, params["days"])
    target = (hour + 2) % 24                               # decided now, filled at the next close, earned over the hour after that
    picked = np.array([table.at[ts, h] if h in table.columns else np.nan for ts, h in zip(prices.index, target)], dtype=float)
    side = np.where(np.abs(picked) > params["t_bar"], np.sign(picked), 0.0)
    weights = pd.DataFrame({c: side for c in prices.columns}, index=prices.index)
    return weights.fillna(0.0) / len(prices.columns)
'''},
    {"title": "Reversal after extreme cross-sectional dispersion among crypto majors",
     "reason": "Short-horizon reversal is the price of liquidity provision (Nagel 2012, Review of Financial Studies, 'Evaporating liquidity'): returns "
               "to buying recent losers and selling recent winners rise when liquidity is scarce. Among five coins that share one dominant factor, an "
               "hour in which one coin separates sharply from the rest is more likely a liquidity shock than news about all of crypto. Rule: when "
               "the gap between the best and worst coin over the last L hours is more than k standard deviations above its own 7-day norm, buy the "
               "worst and short the best in equal size for four hours, then flat. Dollar-neutral, trades only on extreme hours. Falsified if "
               "extreme dispersion is followed by continuation (news) rather than reversal.",
     "universe": "binance_spot/majors_1h", "instruments": ["binance_spot:BTCUSDT", "binance_spot:ETHUSDT", "binance_spot:SOLUSDT", "binance_spot:BNBUSDT", "binance_spot:XRPUSDT"],
     "code": HEAD + '''PARAM_GRID = {"lookback": [1, 4], "k": [2.0, 3.0]}


def signal(prices, volumes, funding, params, features=None):
    move = prices.pct_change(params["lookback"])
    spread = move.max(axis=1) - move.min(axis=1)
    z = (spread - spread.rolling(168).mean()) / spread.rolling(168).std()
    extreme = (z > params["k"]) & move.notna().all(axis=1)
    worst, best = move.idxmin(axis=1), move.idxmax(axis=1)
    entry = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    for column in prices.columns:
        entry[column] = np.where(extreme & (worst == column), 0.5, np.where(extreme & (best == column), -0.5, np.where(extreme, 0.0, np.nan)))
    return entry.ffill(limit=3).fillna(0.0)                 # held four hours from the fill, then flat
'''},
]


def main() -> None:
    from mqlab import Lab, pipeline
    llm = sys.argv[sys.argv.index("--llm") + 1] if "--llm" in sys.argv else None
    out = pipeline.submit(Lab(), IDEAS, source="pilot", llm=llm)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
