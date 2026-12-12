import numpy as np
import pandas as pd

PARAM_GRID = {
    "attention_measure": ["abs_return", "volume"],
    "attention_quantile": [0.7, 0.8],
    "overnight_quantile": [0.7, 0.8],
}

def signal(prices, volumes, funding, params, features):
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    if features is None or "calendar" not in features or "open" not in features:
        return out

    cal = features["calendar"]
    session_first = cal.get("session_first_bar")
    session_last = cal.get("session_last_bar")
    minutes_to_close = cal.get("minutes_to_close")
    opens = features["open"]

    if session_first is None or session_last is None or minutes_to_close is None:
        return out

    # State carried across days
    last_close = None          # close of most recent completed day (day D-1)
    second_last_close = None   # close of day before that (day D-2)
    last_attention = None      # attention of most recent completed day (day D-1)

    # State for current day
    today_short_stocks = None  # stocks shorted at today's open
    current_day_bars = []      # bar indices of current day (for volume attention)

    # Iterate through bars in chronological order
    for bar_idx in prices.index:
        is_first = bool(session_first.loc[bar_idx] == 1) if bar_idx in session_first.index else False
        is_last = bool(session_last.loc[bar_idx] == 1) if bar_idx in session_last.index else False
        mtc = minutes_to_close.loc[bar_idx] if bar_idx in minutes_to_close.index else np.nan

        # --- Start of a new day ---
        if is_first:
            # If we have previous day's data, compute overnight return and select shorts
            if last_close is not None and last_attention is not None:
                curr_open = opens.loc[bar_idx]
                overnight_ret = (curr_open - last_close) / last_close
                overnight_ret = overnight_ret.replace([np.inf, -np.inf], np.nan).dropna()

                attention = last_attention.dropna()
                common = overnight_ret.index.intersection(attention.index)

                if len(common) >= 5:
                    overnight_ret = overnight_ret.loc[common]
                    attention = attention.loc[common]

                    # High attention threshold
                    attn_thresh = attention.quantile(params["attention_quantile"])
                    high_attn_stocks = attention[attention >= attn_thresh].index

                    if len(high_attn_stocks) >= 3:
                        high_attn_overnight = overnight_ret.loc[high_attn_stocks].dropna()
                        if len(high_attn_overnight) >= 3:
                            overnight_thresh = high_attn_overnight.quantile(params["overnight_quantile"])
                            short_stocks = high_attn_overnight[high_attn_overnight >= overnight_thresh].index

                            if len(short_stocks) > 0:
                                weight = -1.0 / len(short_stocks)
                                # ENTER: signal on first bar (executes at close of second bar)
                                for stock in short_stocks:
                                    if stock in out.columns:
                                        out.loc[bar_idx, stock] = weight
                                today_short_stocks = short_stocks
                            else:
                                today_short_stocks = None
                        else:
                            today_short_stocks = None
                    else:
                        today_short_stocks = None
                else:
                    today_short_stocks = None
            else:
                today_short_stocks = None

            # Reset current day bar list
            current_day_bars = [bar_idx]

        # --- During the day (not first bar) ---
        else:
            current_day_bars.append(bar_idx)

            # EXIT condition: second-to-last bar (minutes_to_close <= 60 and > 0, and not first bar)
            # This works for both full days (60 min last bar) and half days (30 min last bar)
            if today_short_stocks is not None and mtc > 0 and mtc <= 60:
                for stock in today_short_stocks:
                    if stock in out.columns:
                        out.loc[bar_idx, stock] = 0.0
                today_short_stocks = None  # prevent re-exit

        # --- End of day ---
        if is_last:
            # Compute attention for this completed day to use for next day
            current_close = prices.loc[bar_idx]

            if params["attention_measure"] == "abs_return":
                if second_last_close is not None:
                    attention = abs((current_close - second_last_close) / second_last_close)
                else:
                    attention = pd.Series(np.nan, index=prices.columns)
            else:  # volume
                if volumes is not None and len(current_day_bars) > 0:
                    attention = volumes.loc[current_day_bars].sum()
                else:
                    attention = pd.Series(np.nan, index=prices.columns)

            attention = attention.replace([np.inf, -np.inf], np.nan)

            # Update state for next day
            second_last_close = last_close
            last_close = current_close
            last_attention = attention

            current_day_bars = []

    return out