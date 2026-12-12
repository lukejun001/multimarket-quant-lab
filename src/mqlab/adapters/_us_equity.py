"""Shared by the US stock data adapters (tiingo, alpaca, massive, yahoo): one cost model and one calendar rule, so
the same share costs the same to trade whichever vendor supplied its bars. Not an adapter itself."""
from __future__ import annotations

import pandas as pd

from mqlab import settings
from mqlab.costs import CostModel

NEW_YORK = "America/New_York"
#: Exchange-traded funds cannot be told from stocks by ticker; these are the ones the lab's universes use.
KNOWN_ETFS = frozenset("SPY QQQ IWM DIA EFA EEM TLT IEF SHY LQD HYG GLD SLV USO VNQ XLB XLE XLF XLI XLK XLP XLU XLV XLY XLC XLRE VTI VOO BND".split())


#: Alpaca Securities' brokerage fee schedule, revised 2026-11-17 (read 2026-12-03): no commission on US stocks and ETFs
#: for retail order flow; the regulators' fees are passed through at these rates.
ALPACA_SEC_FEE_PER_DOLLAR_SOLD = 0.0000206      # SEC transaction fee: sells only ($20.60 per $1,000,000 sold)
ALPACA_TAF_PER_SHARE_SOLD = 0.0                 # FINRA trading activity fee: sells only (the schedule lists $0)
ALPACA_CAT_PER_SHARE = 0.000003                 # consolidated audit trail fee: buys and sells
BROKERS = ("alpaca", "ibkr_fixed")


def us_stock_cost_model(etf: bool, broker: str | None = None) -> CostModel:
    """What a US stock or ETF costs to trade at one broker: `costs.us_equities` in lab.toml unless `broker` is given.
    The broker decides the fees and the financing rates; spread, slippage and impact do not depend on it and are
    assumptions here unless an adapter has measured them."""
    broker = broker or settings.get("costs", "us_equities")
    assumed = dict(half_spread_bps=1.0 if etf else 2.0, slippage_bps=1.0, impact_coeff=0.0075, max_participation=0.05, settlement="T+1")
    market = ("Half-spread, slippage and impact (sqrt law, Y = 0.5, 1.5 % daily volatility) are assumptions unless the adapter says it "
              "measured them; hard-to-borrow names cost far more to short.")
    if broker == "alpaca":
        return CostModel(
            fee_bps=ALPACA_SEC_FEE_PER_DOLLAR_SOLD / 2 * 1e4,                       # a sale pays it, a purchase does not: half on every trade
            fee_per_unit=ALPACA_TAF_PER_SHARE_SOLD / 2 + ALPACA_CAT_PER_SHARE,
            borrow_bps_annual=0.0 if etf else 30.0, financing_bps_annual=650.0, **assumed,
            notes="Broker: Alpaca (fee schedule revised 2026-11-17). No commission for retail order flow. Passed-through regulatory fees: SEC "
                  "$20.60 per $1,000,000 SOLD, charged here as half that on every trade (exact over a round trip); FINRA trading activity fee $0; "
                  "audit-trail fee $0.000003 a share on buys and sells. Each is rounded up to a cent per account per day, which is not modelled "
                  "and only matters for accounts of a few hundred dollars. Margin interest 6.50 % (published). Easy-to-borrow shares cost nothing "
                  "to short at Alpaca; the ETFs here are ASSUMED easy to borrow, and stocks keep a 0.30 % assumption. A broker that charges no "
                  "commission is paid by the firms that fill its orders, so a fill can be slightly worse than the quote: the slippage term "
                  "stands for that. " + market,
            sources=("https://files.alpaca.markets/disclosures/library/BrokFeeSched.pdf",))
    if broker == "ibkr_fixed":
        return CostModel(
            fee_per_unit=0.005, min_fee=1.0, max_fee_frac=0.01,     # published fixed-rate US stock tier: $0.005/share, $1 minimum, 1 % cap
            borrow_bps_annual=30.0, financing_bps_annual=550.0, **assumed,
            notes="Broker: Interactive Brokers, fixed tier: $0.005 a share, $1 minimum an order, capped at 1 % (published). The 0.30 % "
                  "general-collateral borrow fee and the 5.5 % margin rate are assumptions. SEC and FINRA sell-side fees (a few cents per "
                  "$1,000) are not charged. " + market,
            sources=("https://www.interactivebrokers.com/en/pricing/commissions-stocks.php",))
    raise ValueError(f"lab.toml: costs.us_equities must be one of {BROKERS}, not {broker!r}")


def session_dates(stamps: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Daily bars stamped at New York midnight (04:00 or 05:00 UTC) -> 00:00 UTC of that trading date, named "ts"."""
    local = stamps.tz_convert(NEW_YORK).tz_localize(None).normalize()
    return pd.DatetimeIndex(local).tz_localize("UTC").rename("ts")


def session_is_final(date: pd.Timestamp, now: pd.Timestamp, hour: int = 17) -> bool:
    """Whether the daily bar for trading date `date` (00:00 UTC stamp) can be final: its New York day has passed `hour`:00."""
    return now.tz_convert(NEW_YORK) >= (date.tz_localize(None).tz_localize(NEW_YORK) + pd.Timedelta(hours=hour))


def regular_hours(index: pd.DatetimeIndex, minutes: int) -> pd.Series:
    """Mask of intraday bars that lie in the regular session (09:30-16:00 New York). An hourly bar is stamped on the
    hour, so the one starting 09:00 holds the opening half hour and is kept."""
    local = index.tz_convert(NEW_YORK)
    start = local.hour * 60 + local.minute
    first = 9 * 60 if minutes >= 60 else 9 * 60 + 30
    keep = (start >= first) & (start < 16 * 60) & (local.day_of_week < 5)
    if len(index):                                # on a half day the session ends at 13:00; later bars are after-hours trades
        from mqlab.calendar_features import half_days, trading_days
        dates = pd.DatetimeIndex(local.tz_localize(None).normalize())
        early = half_days(trading_days(dates.min(), dates.max()))
        keep &= ~(dates.isin(early) & (start >= 13 * 60))
    return pd.Series(keep, index=index)
