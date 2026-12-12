"""Published effects for the lab to test (intraday ones, and since 2026-12-04 ones held for days to a month), so that an idea starts from evidence someone else already
found instead of from a language model's guess.

Each entry names the paper, states the effect in a form that can be coded from bars and the calendar features, and
says which kind of universe it needs; an effect built on a per-instrument input (earnings days, SEC fundamentals,
CFTC positioning, insider transactions, short sales: mqlab/instrument_inputs.py) names it in `needs["inputs"]` and fits only universes that have it. A proposer is shown the entries no idea has covered yet and asked to pick one;
its proposal carries the entry's key (`published_effect`), which is how coverage is counted. `tested_as` lists ideas
that covered an entry before that field existed.

A published effect is not a working strategy: most were measured before costs, many have weakened since publication,
and the two already tested here failed (one outright, one on replication). The judge treats these ideas exactly like
any other.
"""
from __future__ import annotations

from typing import Any

EFFECTS: tuple[dict[str, Any], ...] = (
    {"key": "market_intraday_momentum",
     "citation": "Gao, Han, Li and Zhou (2018), 'Market intraday momentum', Journal of Financial Economics 129(2)",
     "claim": "The index ETF's return over the first half hour of the session (from the previous close) predicts its return over the last half hour, in the same direction.",
     "needs": {"market_types": ["etf"], "intervals": ["15m"]}, "tested_as": [122]},
    {"key": "hedging_demand_intraday_momentum",
     "citation": "Baltussen, Da, Lammers and Martens (2021), 'Hedging demand and market intraday momentum', Journal of Financial Economics 142(1)",
     "claim": "The return from the previous close until 30 minutes before the close predicts the last 30 minutes, more strongly on days with large moves, "
              "because option and leveraged-fund hedgers must trade in the direction of the day's move before the close.",
     "needs": {"market_types": ["etf"], "intervals": ["15m"]}, "tested_as": [123]},
    {"key": "intraday_periodicity_cross_section",
     "citation": "Heston, Korajczyk and Sadka (2010), 'Intraday patterns in the cross-section of stock returns', Journal of Finance 65(4)",
     "claim": "A stock that did relatively well in a given intraday interval tends to do relatively well in the same interval on following days. "
              "Rank stocks on their average return in this same interval over past days, go long the top and short the bottom for that interval only.",
     "needs": {"market_types": ["equity"], "intervals": ["1h", "30m", "15m"]}, "tested_as": []},
    {"key": "overnight_intraday_tug_of_war",
     "citation": "Lou, Polk and Skouras (2019), 'A tug of war: overnight versus intraday expected returns', Journal of Financial Economics 134(1)",
     "claim": "Stocks whose past returns came overnight (close to open) keep earning overnight and underperform during the day; stocks whose past returns "
              "came intraday do the reverse. During the session only, short the stocks with the highest trailing overnight-minus-intraday return and buy "
              "those with the lowest; be flat overnight.",
     "needs": {"market_types": ["equity"], "intervals": ["1h", "30m", "15m"]}, "tested_as": []},
    {"key": "pre_fomc_drift",
     "citation": "Lucca and Moench (2015), 'The pre-FOMC announcement drift', Journal of Finance 70(1)",
     "claim": "US equities earn a large part of their excess return in the 24 hours before scheduled Federal Reserve announcements. Hold the index ETF "
              "from the afternoon before a scheduled decision day until just before the 14:00 statement, and nothing otherwise "
              "(calendar: trading_days_to_fomc, fomc_day, fomc_statement_out).",
     "needs": {"market_types": ["etf"], "intervals": ["1h", "15m"]}, "tested_as": []},
    {"key": "reversal_as_liquidity_provision",
     "citation": "Nagel (2012), 'Evaporating liquidity', Review of Financial Studies 25(7)",
     "claim": "Buying recent relative losers and selling recent relative winners earns the reward for providing liquidity, and that reward rises with the VIX. "
              "A cross-sectional short-horizon reversal among large stocks, sized up or switched on when the VIX is high (context: vix).",
     "needs": {"market_types": ["equity"], "intervals": ["1h", "30m", "15m"]}, "tested_as": []},
    {"key": "residual_reversal_statistical_arbitrage",
     "citation": "Avellaneda and Lee (2010), 'Statistical arbitrage in the US equities market', Quantitative Finance 10(7)",
     "claim": "The part of a stock's (or a sector's) return not explained by the market mean-reverts. Regress each instrument on the market over a rolling "
              "window, track the cumulative residual, and trade against it when it is stretched by more than a threshold in its own standard deviations, "
              "hedged with the market; exit when it has come back.",
     "needs": {"market_types": ["equity", "etf"], "intervals": ["1h", "30m", "15m"], "min_instruments": 6}, "tested_as": []},
    {"key": "large_lead_small",
     "citation": "Lo and MacKinlay (1990), 'When are contrarian profits due to stock market overreaction?', Review of Financial Studies 3(2)",
     "claim": "Returns of large companies lead returns of small companies. The large-company ETF's last move predicts the small-company ETF's next move "
              "in the same direction (SPY or QQQ leading IWM).",
     "needs": {"market_types": ["etf"], "intervals": ["15m", "1h"]}, "tested_as": []},
    {"key": "opening_range_breakout",
     "citation": "Zarattini and Aziz (2023), 'Can day trading really be profitable? Evidence of sustainable long-term profits from opening range breakout "
                 "(ORB) day trading strategy vs. benchmark in the US stock market', SSRN working paper",
     "claim": "The direction of the first bar of the session tends to persist. Enter in that direction when price leaves the first bar's range, "
              "stop out at the other side of the range, and close at the end of the session.",
     "needs": {"market_types": ["etf"], "intervals": ["15m"]}, "tested_as": []},
    {"key": "noise_band_intraday_momentum",
     "citation": "Zarattini, Aziz and Barbon (2024), 'Beat the market: an effective intraday momentum strategy for S&P500 ETF (SPY)', SSRN working paper",
     "claim": "Around the session's open draw a band whose width at each time of day is the average absolute move from the open to that time over the past "
              "two weeks. A move outside the band signals demand that persists: go with it, trail a stop at the band, and be flat at the close.",
     "needs": {"market_types": ["etf"], "intervals": ["15m"]}, "tested_as": []},
    {"key": "attention_overnight_reversal",
     "citation": "Berkman, Koch, Tuttle and Zhang (2012), 'Paying attention: overnight returns and the hidden cost of buying at the open', "
                 "Journal of Financial and Quantitative Analysis 47(4)",
     "claim": "Stocks that caught attention the day before (unusually large absolute return or volume) open too high as individual investors buy at the "
              "open, then give it back during the day. Short the high-attention stocks with the largest overnight rise after the first bar and cover at the close.",
     "needs": {"market_types": ["equity"], "intervals": ["1h", "30m", "15m"]}, "tested_as": []},
    {"key": "beta_earned_overnight",
     "citation": "Hendershott, Livdan and Roesch (2020), 'Asset pricing: a tale of night and day', Journal of Financial Economics 138(3)",
     "claim": "High-beta stocks earn their premium overnight and give it back during the day: intraday, the relation between beta and return is negative. "
              "During the session only, buy low-beta and short high-beta stocks (beta from a rolling window of past returns), market-neutral, flat overnight.",
     "needs": {"market_types": ["equity"], "intervals": ["1h", "30m", "15m"]}, "tested_as": []},
    # ---- held for days to a month, on daily bars -----------------------------------------------------------------------
    {"key": "turn_of_month",
     "citation": "Lakonishok and Smidt (1988), 'Are seasonal anomalies real? A ninety-year perspective', Review of Financial Studies 1(4); "
                 "McConnell and Xu (2008), 'Equity returns at the turn of the month', Financial Analysts Journal 64(2)",
     "claim": "The stock market's excess return has come almost entirely in the few days around the turn of the month: the last trading day of a month "
              "and the first three of the next. Hold the index over those days and cash otherwise (calendar: trading_days_to_month_end, trading_day_of_month).",
     "needs": {"market_types": ["etf", "equity", "future"], "intervals": ["1d"]}, "tested_as": []},
    {"key": "pre_fomc_drift_daily",
     "citation": "Lucca and Moench (2015), 'The pre-FOMC announcement drift', Journal of Finance 70(1)",
     "claim": "Measured with daily closes: US equities earn an outsized return from the close of the day before a scheduled Federal Reserve decision "
              "to the close of the decision day. Hold the index over that one day and nothing otherwise (calendar: trading_days_to_fomc, fomc_day).",
     "needs": {"market_types": ["etf", "future"], "intervals": ["1d"]}, "tested_as": []},
    {"key": "fomc_cycle_even_weeks",
     "citation": "Cieslak, Morse and Vissing-Jorgensen (2019), 'Stock returns over the FOMC cycle', Journal of Finance 74(5)",
     "claim": "Since 1994 the equity premium has been earned in weeks 0, 2, 4 and 6 of the Federal Reserve's meeting cycle, counted in five-trading-day "
              "weeks with week 0 starting the day before a scheduled meeting ends. Hold the index in even weeks only "
              "(calendar: trading_days_to_fomc is 0 on the decision day; count bars since the last one).",
     "needs": {"market_types": ["etf", "future"], "intervals": ["1d"]}, "tested_as": []},
    {"key": "volatility_managed",
     "citation": "Moreira and Muir (2017), 'Volatility-managed portfolios', Journal of Finance 72(4)",
     "claim": "Scaling exposure to a risk premium by the inverse of its own realized variance over the previous month raises its Sharpe ratio: variance is "
              "persistent, and expected return does not rise with it. Rebalance monthly, with exposure capped at 1.",
     "needs": {"market_types": ["etf", "future", "equity"], "intervals": ["1d"]}, "tested_as": []},
    {"key": "betting_against_beta",
     "citation": "Frazzini and Pedersen (2014), 'Betting against beta', Journal of Financial Economics 111(1)",
     "claim": "Low-beta assets earn more per unit of risk than high-beta ones because constrained investors bid up high beta. Buy the low-beta half and "
              "short the high-beta half (beta from a rolling window against the equal-weighted group), sized so the book's beta is zero; rebalance monthly.",
     "needs": {"market_types": ["equity", "etf"], "intervals": ["1d"], "min_instruments": 8}, "tested_as": []},
    {"key": "option_expiration_week",
     "citation": "Stivers and Sun (2013), 'Returns and option activity over the option-expiration week for S&P 100 stocks', Journal of Banking & Finance 37(11)",
     "claim": "Large US stocks have earned markedly more in the week of monthly option expiration (the week of the third Friday) than in other weeks. "
              "Hold large stocks or the index in that week only (calendar: opex_week).",
     "needs": {"market_types": ["equity", "etf"], "intervals": ["1d"]}, "tested_as": []},
    {"key": "fifty_two_week_high",
     "citation": "George and Hwang (2004), 'The 52-week high and momentum investing', Journal of Finance 59(5)",
     "claim": "How close a stock's price is to its 52-week high predicts its return better than its past return does, and without the later reversal. "
              "Buy the stocks nearest their 52-week high and short those farthest from it; rebalance monthly.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 8}, "tested_as": []},
    {"key": "industry_momentum",
     "citation": "Moskowitz and Grinblatt (1999), 'Do industries explain momentum?', Journal of Finance 54(4)",
     "claim": "Industries that outperformed over the past six months keep outperforming: buy the top industries and short the bottom ones, monthly.",
     "needs": {"market_types": ["etf"], "intervals": ["1d"], "min_instruments": 8}, "tested_as": [77]},
    # Cross-sectional effects that need breadth: one rule ranked over hundreds of stocks. A test on ten or forty names
    # says little about them, so those that were tried narrowly earlier are listed again here under a "_broad" key.
    {"key": "momentum_12_1_broad",
     "citation": "Jegadeesh and Titman (1993), 'Returns to buying winners and selling losers: Implications for stock market efficiency', Journal of Finance 48(1)",
     "claim": "Stocks that did best over the past year keep beating those that did worst for months afterwards. Rank a broad set of stocks on the return "
              "from 12 months ago to 1 month ago (skip the latest month), buy the top tenth and short the bottom tenth, equal-weighted; rebalance monthly.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100}, "tested_as": []},
    {"key": "short_term_reversal_broad",
     "citation": "Jegadeesh (1990), 'Evidence of predictable behavior of security returns', Journal of Finance 45(3); "
                 "Lehmann (1990), 'Fads, martingales, and market efficiency', Quarterly Journal of Economics 105(1)",
     "claim": "Last month's losers beat last month's winners over the next month, and the same holds week to week: a payment for supplying liquidity. "
              "Rank on the prior month's (or week's) return, buy the bottom tenth and short the top tenth. Turnover is high, so costs are the test.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100}, "tested_as": []},
    {"key": "idiosyncratic_volatility",
     "citation": "Ang, Hodrick, Xing and Zhang (2006), 'The cross-section of volatility and expected returns', Journal of Finance 61(1)",
     "claim": "Stocks whose returns over the past month were most volatile after removing the market's move earn abnormally little the next month. "
              "Each month short the fifth with the highest residual volatility and buy the fifth with the lowest (residual here: against the "
              "equal-weighted return of the group, the paper used three factors).",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100}, "tested_as": []},
    {"key": "max_daily_return_lottery",
     "citation": "Bali, Cakici and Whitelaw (2011), 'Maxing out: Stocks as lotteries and the cross-section of expected returns', Journal of Financial Economics 99(2)",
     "claim": "Stocks with the largest single-day gain over the past month are bought as lottery tickets and underperform the next month. "
              "Each month short the tenth with the highest maximum daily return of the last month and buy the tenth with the lowest.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100}, "tested_as": []},
    {"key": "residual_momentum",
     "citation": "Blitz, Huij and Martens (2011), 'Residual momentum', Journal of Empirical Finance 18(3)",
     "claim": "Momentum measured on the part of each stock's return that the market does not explain earns about what ordinary momentum earns with "
              "roughly half the volatility, and suffers less in rebounds. Rank on the 12-to-1-month residual return scaled by its own volatility "
              "(residual here: from a rolling regression on the equal-weighted group return; the paper used three factors); long the top tenth, short the bottom.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100}, "tested_as": []},
    {"key": "intermediate_horizon_momentum",
     "citation": "Novy-Marx (2012), 'Is momentum really momentum?', Journal of Financial Economics 103(3)",
     "claim": "The return from 12 to 7 months ago predicts next month's return better than the return over the latest 6 months does. "
              "Rank on the 12-to-7-month return only; long the top tenth, short the bottom tenth; rebalance monthly.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100}, "tested_as": []},
    {"key": "low_volatility_broad",
     "citation": "Blitz and van Vliet (2007), 'The volatility effect: Lower risk without lower return', Journal of Portfolio Management 34(1)",
     "claim": "Stocks with low past volatility have earned about as much as, or more than, stocks with high past volatility, so far more per unit of risk. "
              "Rank on the volatility of the past one to three years; buy the lowest fifth and short the highest fifth, sized so the two sides carry "
              "equal risk; rebalance monthly or quarterly.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100}, "tested_as": []},
    {"key": "fifty_two_week_high_broad",
     "citation": "George and Hwang (2004), 'The 52-week high and momentum investing', Journal of Finance 59(5)",
     "claim": "The same effect as fifty_two_week_high, on the breadth it was reported on: across hundreds of stocks, buy the tenth nearest their "
              "52-week high and short the tenth farthest from it; rebalance monthly. (Tried here before on ten stocks only.)",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100}, "tested_as": []},
    {"key": "betting_against_beta_broad",
     "citation": "Frazzini and Pedersen (2014), 'Betting against beta', Journal of Financial Economics 111(1)",
     "claim": "The same effect as betting_against_beta, across hundreds of stocks: buy the low-beta tenth and short the high-beta tenth (beta from a "
              "rolling window against the equal-weighted group), sized so the book's beta is zero; rebalance monthly. (Tried here before on forty stocks only.)",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100}, "tested_as": []},
    # ---- effects that need the point-in-time inputs (since 2026-12-09): offered only where a universe's "inputs" has them --------
    {"key": "post_earnings_announcement_drift",
     "citation": "Bernard and Thomas (1989), 'Post-earnings-announcement drift: Delayed price response or risk premium?', Journal of Accounting Research 27 (Supplement)",
     "claim": "Prices keep moving for about 60 trading days in the direction of an earnings surprise. Measure the surprise either by the stock's return "
              "relative to the group on its reaction day (earnings_day is 1 on that bar) or by the seasonal change in quarterly net income (sec_net_income "
              "now minus the same quarter a year earlier, only where sec_net_income_period_days is about 90, scaled by sec_total_assets). After each "
              "release buy the stocks with the most positive surprises and short the most negative, and hold each for about 60 trading days.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100, "inputs": ["earnings_day"]}, "tested_as": []},
    {"key": "earnings_announcement_premium",
     "citation": "Frazzini and Lamont (2007), 'The earnings announcement premium and trading volume', NBER Working Paper 13090",
     "claim": "Stocks earn more in the days around an expected earnings announcement than at other times, as attention brings in buyers. The date "
              "must be predicted from earlier releases, not read off earnings_day (which is known only on the day): a company reports about every 63 "
              "trading days, so one whose last earnings_day was about 55 to 60 trading days ago (or about 250 ago, a year earlier) is due. Buy the "
              "stocks due to report in the next few days against the others and exit after the release.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100, "inputs": ["earnings_day"]}, "tested_as": []},
    {"key": "accruals",
     "citation": "Sloan (1996), 'Do stock prices fully reflect information in accruals and cash flows about future earnings?', The Accounting Review 71(3)",
     "claim": "The accrual part of earnings persists less than the cash part, and prices do not see it: companies with high accruals underperform. "
              "Accruals = (sec_net_income - sec_operating_cash_flow) / sec_total_assets, on fiscal-year figures (sec_net_income_period_days and "
              "sec_operating_cash_flow_period_days about 365; a 10-Q cash flow is year to date, so never mix periods). Buy the tenth with the lowest "
              "accruals and short the tenth with the highest; rebalance monthly.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100, "inputs": ["sec_fundamentals"]}, "tested_as": []},
    {"key": "gross_profitability",
     "citation": "Novy-Marx (2013), 'The other side of value: The gross profitability premium', Journal of Financial Economics 108(1)",
     "claim": "Gross profit over total assets predicts returns about as well as book-to-market does: profitable companies earn more. Rank on fiscal-year "
              "sec_gross_profit / sec_total_assets, buy the top tenth and short the bottom tenth; rebalance monthly. sec_gross_profit is present for "
              "under half the companies here (banks, insurers, utilities and many others never report it), so rank only among those that have it.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100, "inputs": ["sec_fundamentals"]}, "tested_as": []},
    {"key": "asset_growth",
     "citation": "Cooper, Gulen and Schill (2008), 'Asset growth and the cross-section of stock returns', Journal of Finance 63(4)",
     "claim": "Companies that grew their total assets the most over the past year earn less afterwards than those that grew least. Growth = "
              "sec_total_assets now over its value about 252 trading days earlier, minus 1. Buy the tenth with the lowest growth and short the tenth with "
              "the highest; rebalance yearly (end of June in the paper) or monthly.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100, "inputs": ["sec_fundamentals"]}, "tested_as": []},
    {"key": "share_issuance",
     "citation": "Pontiff and Woodgate (2008), 'Share issuance and cross-sectional returns', Journal of Finance 63(2)",
     "claim": "Companies that issued shares over the past year underperform and those that bought shares back outperform. Use the change in "
              "sec_shares_outstanding over about 252 trading days. The count is as filed and NOT adjusted for splits: a split shows as a jump by a whole "
              "ratio (2x, 3x, 0.5x), so drop changes that size. Buy the tenth with the largest reduction, short the tenth with the largest increase; monthly.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100, "inputs": ["sec_fundamentals"]}, "tested_as": []},
    {"key": "macro_announcement_premium",
     "citation": "Savor and Wilson (2013), 'How much do investors care about macroeconomic risk? Evidence from scheduled economic announcements', "
                 "Journal of Financial and Quantitative Analysis 48(2)",
     "claim": "The stock market's excess return is far higher on days when the employment report, CPI or an FOMC decision is announced than on "
              "other days. Hold the index ETF or future from the close before a release day to the close of the release day, and cash otherwise "
              "(calendar: trading_days_to_jobs_report, trading_days_to_cpi, trading_days_to_fomc; mind the one-bar delay between a weight and its trade). "
              "The paper also used PPI, which the lab does not have.",
     "needs": {"market_types": ["etf", "future"], "intervals": ["1d"]}, "tested_as": []},
    {"key": "hedging_pressure",
     "citation": "de Roon, Nijman and Veld (2000), 'Hedging pressure effects in futures markets', Journal of Finance 55(3)",
     "claim": "Futures risk premia depend on hedging pressure: where hedgers (commercials) are net short, speculators are paid to be long, and the "
              "future earns more. Rank the instruments on cot_comm_net_share (hedgers' net long as a share of open interest, known from the Monday after "
              "each Friday release); buy those where hedgers are most net short and short those where they are most net long; rebalance weekly.",
     "needs": {"market_types": ["future", "fx"], "intervals": ["1d"], "min_instruments": 4, "inputs": ["cot_positioning"]}, "tested_as": []},
    {"key": "insider_purchases",
     "citation": "Lakonishok and Lee (2001), 'Are insider trades informative?', Review of Financial Studies 14(1)",
     "claim": "Stocks that officers and directors have been buying on the open market outperform afterwards, and insider purchases predict returns more "
              "than insider sales do. Rank on insider_buy_value_90d or insider_buyers_90d (filing-date based, usable from the day after the filing; 0 where "
              "there were none, so rank among the companies with buying, and scale the dollars by company size, for example by price times "
              "sec_shares_outstanding). Buy the companies with the most recent insider buying and hold for a few weeks to months; sales are a weaker signal.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100, "inputs": ["insider_transactions"]}, "tested_as": []},
    {"key": "opportunistic_insider_trades",
     "citation": "Cohen, Malloy and Pomorski (2012), 'Decoding inside information', Journal of Finance 67(3)",
     "claim": "In the paper, insiders who trade out of routine (the same month every year) carry no information, while opportunistic traders' trades "
              "predict returns. The lab's inputs do not separate the two, so this is a test of aggregate insider buying: buy companies where "
              "insider_buyers_90d is at least 2 or insider_net_buy_ratio_90d is high, and expect a weaker effect than the paper's. Several different "
              "insiders buying (insider_buyers_90d) is the closest the inputs get to a trade that is not routine.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100, "inputs": ["insider_transactions"]}, "tested_as": []},
    {"key": "informed_short_selling",
     "citation": "Boehmer, Jones and Zhang (2008), 'Which shorts are informed?', Journal of Finance 63(2)",
     "claim": "Heavily shorted stocks underperform: short sellers' daily flow predicts returns over the following weeks. Rank on short_volume_ratio_20d "
              "(or the day's short_volume_ratio against the company's own recent level), buy the tenth with the lowest and short the tenth with the "
              "highest; rebalance weekly or monthly. The input starts in August 2018, so the rule is flat before that and its measured Sharpe is "
              "diluted; short-sale volume covers only trades reported to FINRA facilities.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100, "inputs": ["short_activity"]}, "tested_as": []},
    {"key": "short_interest",
     "citation": "Desai, Ramesh, Thiagarajan and Balachandran (2002), 'An investigation of the informational role of short interest in the Nasdaq market', "
                 "Journal of Finance 57(5)",
     "claim": "Stocks with high short interest earn low returns afterwards. Short interest is shares short, so scale it: short_interest divided by "
              "sec_shares_outstanding (as filed, not split-adjusted), or use short_days_to_cover. Reports come twice a month, usable after FINRA "
              "publishes them (about 8 trading days after settlement). Buy the tenth with the lowest ratio and short the tenth with the highest; "
              "rebalance after each report. The inputs start in 2018, so the rule is flat before that and its measured Sharpe is diluted.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100, "inputs": ["short_activity"]}, "tested_as": []},
    {"key": "days_to_cover",
     "citation": "Hong, Li, Ni, Scheinkman and Yan (2016), 'Days to cover and stock returns', NBER Working Paper 21166",
     "claim": "Days to cover (short interest over average daily volume) predicts returns better than short interest alone: stocks with high days to cover "
              "underperform. Use short_days_to_cover (NaN where FINRA prints no usable figure), buy the tenth with the lowest and short the tenth with "
              "the highest; rebalance after each twice-monthly report. The input starts in 2018, so the rule is flat before that and its measured Sharpe "
              "is diluted.",
     "needs": {"market_types": ["equity"], "intervals": ["1d"], "min_instruments": 100, "inputs": ["short_activity"]}, "tested_as": []},
)
KEYS = {e["key"] for e in EFFECTS}


def universe_inputs(universe: dict[str, Any]) -> list[str]:
    """The per-instrument input groups a universe has: its "inputs" field, or worked out from its instruments."""
    if universe.get("inputs") is not None:
        return list(universe["inputs"])
    from mqlab.instrument_inputs import groups
    return groups(universe.get("instruments", []), universe.get("interval"))


def fits(effect: dict[str, Any], universe: dict[str, Any]) -> bool:
    need = effect["needs"]
    return (universe.get("market_type") in need["market_types"] and universe.get("interval") in need["intervals"]
            and len(universe.get("instruments", [])) >= need.get("min_instruments", 1)
            and set(need.get("inputs", ())) <= set(universe_inputs(universe)))


MAX_UNJUDGED = 2          # attempts that never produced a judgeable backtest before an effect stops being offered


def _judged(db, hypothesis_id: int) -> bool:
    """False when the idea's code never gave the judge anything: it failed, or it traded too little to be judged. An idea
    not yet tested counts as judged, so the same effect is not handed out twice in one session."""
    verdict = db.latest_verdict(hypothesis_id)
    if verdict is None or verdict["verdict"] in ("promising", "negative"):
        return True
    return verdict["verdict"] == "inconclusive" and "best_params" in (verdict.get("details") or {})


def attempts(db) -> dict[str, dict[str, list[int]]]:
    """{effect key: {"tested": ids of ideas that were judged on it, "unjudged": ids whose code never traded enough or
    failed}}, from each idea's `published_effect` and the entries' own `tested_as` lists."""
    out = {e["key"]: {"tested": [i for i in e["tested_as"]], "unjudged": []} for e in EFFECTS}
    for h in db.hypotheses():
        key = (h.get("spec") or {}).get("published_effect")
        if key in out and h["id"] not in out[key]["tested"]:
            if _never_coded(db, h["id"]):          # the model was unreachable: the effect was not attempted at all
                continue
            out[key]["tested" if _judged(db, h["id"]) else "unjudged"].append(h["id"])
    return out


def _never_coded(db, hypothesis_id: int) -> bool:
    """True for an idea that ended in "error" without any signal file ever being written for it (the model stopped
    answering). That says nothing about whether the effect can be coded, so it does not count as an attempt."""
    verdict = db.latest_verdict(hypothesis_id)
    if verdict is None or verdict["verdict"] != "error":
        return False
    return not any((e.get("meta") or {}).get("code_path") for e in db.experiments(hypothesis_id))


def covered(db) -> dict[str, list[int]]:
    """{effect key: ids of the ideas that tested it}. An idea whose code never traded enough to be judged has not tested
    anything, so it does not count; after MAX_UNJUDGED such attempts the effect is treated as covered anyway, so the lab
    does not spend every day on one effect its models cannot code."""
    return {key: a["tested"] or (a["unjudged"] if len(a["unjudged"]) >= MAX_UNJUDGED else []) for key, a in attempts(db).items()}


def untested(db, universes: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Effects no idea has covered and at least one open universe can host, each with the universes that fit it."""
    done = covered(db)
    out = []
    for e in EFFECTS:
        where = [key for key, u in universes.items() if fits(e, u)]
        if where and not done[e["key"]]:
            out.append({"key": e["key"], "citation": e["citation"], "claim": e["claim"], "universes": where})
    return out
