import pandas as pd
import numpy as np

PARAM_GRID = {
    "z_entry": [2.0, 2.5],
    "z_exit": [0.5],
    "z_stop": [3.5],
    "lookback": [60],
    "position_scale": [2.0]
}


def signal(prices, volumes, funding, params, features):
    """Macro-conditioned ETF pairs mean reversion."""
    # Required instruments
    required = ["SPY", "TLT", "QQQ", "IWM", "GLD"]
    for r in required:
        if r not in prices.columns:
            return pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    
    # Extract price series
    spy = prices["SPY"]
    tlt = prices["TLT"]
    qqq = prices["QQQ"]
    iwm = prices["IWM"]
    gld = prices["GLD"]
    
    lookback = params.get("lookback", 60)
    z_entry = params.get("z_entry", 2.0)
    z_exit = params.get("z_exit", 0.5)
    z_stop = params.get("z_stop", 3.5)
    pos_scale = params.get("position_scale", 2.0)
    
    # Compute log price ratios
    ratio_spy_tlt = np.log(spy / tlt)
    ratio_qqq_iwm = np.log(qqq / iwm)
    ratio_gld_tlt = np.log(gld / tlt)
    
    # Rolling z-scores (no lookahead: use only past data up to current bar)
    def rolling_zscore(series, window):
        mean = series.rolling(window, min_periods=window).mean()
        std = series.rolling(window, min_periods=window).std()
        z = (series - mean) / std
        return z
    
    z_spy_tlt = rolling_zscore(ratio_spy_tlt, lookback)
    z_qqq_iwm = rolling_zscore(ratio_qqq_iwm, lookback)
    z_gld_tlt = rolling_zscore(ratio_gld_tlt, lookback)
    
    # Macro regime signals from context (daily, already lagged)
    ctx = features.get("context") if features else None
    
    # SPY/TLT regime: yield curve steepening + VIX rising (risk-off)
    # or flattening + VIX falling (risk-on)
    regime_spy_tlt = pd.Series(0.0, index=prices.index)
    if ctx is not None:
        yc = ctx.get("yield_curve_10y_2y")
        vix = ctx.get("vix")
        if yc is not None and vix is not None:
            # Rising/falling over recent bars (5-bar slope)
            yc_slope = yc.diff(5)
            vix_slope = vix.diff(5)
            # Risk-off: steepening (yc rising) + VIX rising
            risk_off = (yc_slope > 0) & (vix_slope > 0)
            # Risk-on: flattening (yc falling) + VIX falling
            risk_on = (yc_slope < 0) & (vix_slope < 0)
            regime_spy_tlt = risk_off.astype(float) - risk_on.astype(float)  # +1 risk-off, -1 risk-on
    
    # QQQ/IWM regime: credit spreads widening/tightening
    regime_qqq_iwm = pd.Series(0.0, index=prices.index)
    if ctx is not None:
        hyg = ctx.get("credit_hyg")
        hys = ctx.get("high_yield_spread")
        spread = None
        if hyg is not None and hys is not None:
            spread = (hyg + hys) / 2
        elif hyg is not None:
            spread = hyg
        elif hys is not None:
            spread = hys
        if spread is not None:
            spread_slope = spread.diff(5)
            widening = spread_slope > 0
            tightening = spread_slope < 0
            regime_qqq_iwm = widening.astype(float) - tightening.astype(float)  # +1 widening, -1 tightening
    
    # GLD/TLT regime: real yields rising + breakevens falling (anti-inflation)
    # or real yields falling + breakevens rising (pro-inflation)
    regime_gld_tlt = pd.Series(0.0, index=prices.index)
    if ctx is not None:
        ry = ctx.get("real_yield_10y")
        be = ctx.get("breakeven_inflation_10y")
        if ry is not None and be is not None:
            ry_slope = ry.diff(5)
            be_slope = be.diff(5)
            # Anti-inflation: real yields rising + breakevens falling
            anti_inf = (ry_slope > 0) & (be_slope < 0)
            # Pro-inflation: real yields falling + breakevens rising
            pro_inf = (ry_slope < 0) & (be_slope > 0)
            regime_gld_tlt = anti_inf.astype(float) - pro_inf.astype(float)  # +1 anti-inf, -1 pro-inf
    
    # Initialize position DataFrames
    pos_spy = pd.Series(0.0, index=prices.index)
    pos_tlt = pd.Series(0.0, index=prices.index)
    pos_qqq = pd.Series(0.0, index=prices.index)
    pos_iwm = pd.Series(0.0, index=prices.index)
    pos_gld = pd.Series(0.0, index=prices.index)
    
    # State tracking for each pair (0=flat, 1=long first/short second, -1=short first/long second)
    state_spy_tlt = 0
    state_qqq_iwm = 0
    state_gld_tlt = 0
    
    # Iterate bar by bar to avoid lookahead
    for i in range(len(prices)):
        # SPY/TLT pair
        z1 = z_spy_tlt.iloc[i]
        r1 = regime_spy_tlt.iloc[i]
        if not np.isnan(z1):
            if state_spy_tlt == 0:
                # Enter short SPY / long TLT: z > entry AND risk-off regime (r1 > 0)
                if z1 > z_entry and r1 > 0:
                    state_spy_tlt = -1
                # Enter long SPY / short TLT: z < -entry AND risk-on regime (r1 < 0)
                elif z1 < -z_entry and r1 < 0:
                    state_spy_tlt = 1
            elif state_spy_tlt == 1:
                # Long SPY / short TLT: exit if |z| < exit or stop if z > stop
                if abs(z1) < z_exit or z1 > z_stop:
                    state_spy_tlt = 0
            elif state_spy_tlt == -1:
                # Short SPY / long TLT: exit if |z| < exit or stop if z < -stop
                if abs(z1) < z_exit or z1 < -z_stop:
                    state_spy_tlt = 0
        
        # QQQ/IWM pair
        z2 = z_qqq_iwm.iloc[i]
        r2 = regime_qqq_iwm.iloc[i]
        if not np.isnan(z2):
            if state_qqq_iwm == 0:
                # Short QQQ / long IWM: z > entry AND spreads widening (r2 > 0)
                if z2 > z_entry and r2 > 0:
                    state_qqq_iwm = -1
                # Long QQQ / short IWM: z < -entry AND spreads tightening (r2 < 0)
                elif z2 < -z_entry and r2 < 0:
                    state_qqq_iwm = 1
            elif state_qqq_iwm == 1:
                if abs(z2) < z_exit or z2 > z_stop:
                    state_qqq_iwm = 0
            elif state_qqq_iwm == -1:
                if abs(z2) < z_exit or z2 < -z_stop:
                    state_qqq_iwm = 0
        
        # GLD/TLT pair
        z3 = z_gld_tlt.iloc[i]
        r3 = regime_gld_tlt.iloc[i]
        if not np.isnan(z3):
            if state_gld_tlt == 0:
                # Short GLD / long TLT: z > entry AND anti-inflation (r3 > 0)
                if z3 > z_entry and r3 > 0:
                    state_gld_tlt = -1
                # Long GLD / short TLT: z < -entry AND pro-inflation (r3 < 0)
                elif z3 < -z_entry and r3 < 0:
                    state_gld_tlt = 1
            elif state_gld_tlt == 1:
                if abs(z3) < z_exit or z3 > z_stop:
                    state_gld_tlt = 0
            elif state_gld_tlt == -1:
                if abs(z3) < z_exit or z3 < -z_stop:
                    state_gld_tlt = 0
        
        # Position sizing: min(1, scale/|z|) * regime_confidence
        # Regime confidence = |regime_signal| (0 or 1 in our case)
        def calc_size(z, regime, state):
            if state == 0 or np.isnan(z):
                return 0.0
            conf = abs(regime) if not np.isnan(regime) else 0.0
            if conf == 0:
                return 0.0
            size = min(1.0, pos_scale / abs(z)) * conf
            return size * state
        
        size1 = calc_size(z1, r1, state_spy_tlt)
        size2 = calc_size(z2, r2, state_qqq_iwm)
        size3 = calc_size(z3, r3, state_gld_tlt)
        
        # Assign to instruments (dollar-neutral pairs)
        pos_spy.iloc[i] = size1
        pos_tlt.iloc[i] = -size1 + -size3  # TLT in both pairs
        pos_qqq.iloc[i] = size2
        pos_iwm.iloc[i] = -size2
        pos_gld.iloc[i] = size3
    
    # Combine into target weights DataFrame
    targets = pd.DataFrame({
        "SPY": pos_spy,
        "TLT": pos_tlt,
        "QQQ": pos_qqq,
        "IWM": pos_iwm,
        "GLD": pos_gld
    }, index=prices.index)
    
    # Cap gross leverage at 1x per row
    gross = targets.abs().sum(axis=1)
    scale = np.where(gross > 1.0, 1.0 / gross, 1.0)
    targets = targets.mul(scale, axis=0)
    
    # Ensure all required columns present and in same order as prices
    targets = targets.reindex(columns=prices.columns, fill_value=0.0)
    
    return targets
