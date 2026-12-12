import numpy as np
import pandas as pd

PARAM_GRID = {
    "neutral_threshold": [0.01, 0.02],
    "position_size": [0.5, 1.0]
}

def signal(prices, volumes, funding, params, features):
    # Default: hold everything (NaN)
    out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    if features is None:
        return out

    context = features.get("context")
    calendar = features.get("calendar")
    opens = features.get("open")

    if context is None or calendar is None or opens is None:
        return out

    # Required columns
    req_ctx = ["vix", "vix3m"]
    req_cal = ["session_first_bar", "session_last_bar"]
    if not all(c in context.columns for c in req_ctx):
        return out
    if not all(c in calendar.columns for c in req_cal):
        return out

    # Align all inputs to common index (they should already share the same index per contract)
    common_idx = prices.index.intersection(context.index).intersection(calendar.index).intersection(opens.index)
    if len(common_idx) == 0:
        return out

    prices = prices.loc[common_idx]
    context = context.loc[common_idx]
    calendar = calendar.loc[common_idx]
    opens = opens.loc[common_idx]
    out = out.loc[common_idx]

    # Integer positions of session first/last bars
    first_bar_mask = calendar["session_first_bar"].values == 1
    last_bar_mask = calendar["session_last_bar"].values == 1
    first_bar_pos = np.where(first_bar_mask)[0]
    last_bar_pos = np.where(last_bar_mask)[0]

    if len(first_bar_pos) == 0 or len(last_bar_pos) == 0:
        return out

    neutral_thresh = params.get("neutral_threshold", 0.01)
    pos_size = params.get("position_size", 1.0)

    # Pair each session first bar with the next session last bar
    for t0 in first_bar_pos:
        # Find the first last_bar after this first_bar
        later_last = last_bar_pos[last_bar_pos > t0]
        if len(later_last) == 0:
            continue
        t_last = later_last[0]

        t_entry = t0 + 1          # bar where we set entry weight
        t_exit = t_last - 1       # bar where we set exit weight (0)

        if t_entry >= len(prices) or t_exit >= len(prices) or t_entry > t_exit:
            continue

        # Regime from context at session open (t0) — already lagged, no lookahead
        vix = context.iloc[t0]["vix"]
        vix3m = context.iloc[t0]["vix3m"]
        if not (np.isfinite(vix) and np.isfinite(vix3m) and vix > 0):
            continue

        ratio = vix3m / vix
        if ratio > 1 + neutral_thresh:
            regime = 1      # contango → mean reversion
        elif ratio < 1 - neutral_thresh:
            regime = -1     # backwardation → momentum
        else:
            regime = 0      # neutral → no trade

        if regime == 0:
            continue

        # First-hour return at t0: (close - open) / open
        price_t0 = prices.iloc[t0]
        open_t0 = opens.iloc[t0]
        valid_t0 = price_t0.notna() & open_t0.notna() & (open_t0 != 0)
        if not valid_t0.any():
            continue

        first_hour_ret = (price_t0 - open_t0) / open_t0
        first_hour_ret = first_hour_ret[valid_t0]

        # Signal per regime
        if regime == 1:   # contango: mean reversion
            signals = -np.sign(first_hour_ret.values)
        else:             # backwardation: momentum
            signals = np.sign(first_hour_ret.values)

        trade_mask = signals != 0
        if not trade_mask.any():
            continue

        trade_stocks = first_hour_ret.index[trade_mask]
        signals_trade = signals[trade_mask]

        # Only keep stocks with a valid price at the entry bar
        price_entry = prices.iloc[t_entry][trade_stocks]
        valid_entry = price_entry.notna()
        if not valid_entry.any():
            continue

        final_stocks = trade_stocks[valid_entry.values]
        final_signals = signals_trade[valid_entry.values]
        n_final = len(final_stocks)

        # Equal weight per stock, scaled by position_size (gross <= position_size <= 1)
        weight_per = pos_size / n_final
        entry_weights = final_signals * weight_per

        # Write entry weights (only for traded stocks; others stay NaN → hold)
        col_idx = out.columns.get_indexer(final_stocks)
        out.iloc[t_entry, col_idx] = entry_weights

        # Write exit weights (0) on the bar before the session close
        # Only for stocks that still have a price at t_exit
        price_exit = prices.iloc[t_exit][final_stocks]
        valid_exit = price_exit.notna()
        if valid_exit.any():
            exit_stocks = final_stocks[valid_exit.values]
            exit_col_idx = out.columns.get_indexer(exit_stocks)
            out.iloc[t_exit, exit_col_idx] = 0.0

    return out