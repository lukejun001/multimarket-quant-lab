import pandas as pd
import numpy as np

PARAM_GRID = {
    "vix_base": [15, 20, 25],
    "quintile": [0.2],
    "min_vix": [10, 12]
}

def signal(prices, volumes, funding, params, features):
    """
    Cross-sectional hourly reversal scaled by VIX (Nagel 2012).
    
    Each hour: rank stocks by prior hour return, long bottom quintile, short top quintile,
    dollar-neutral, scaled by min(1.0, VIX / vix_base).
    """
    # Output template
    out = pd.DataFrame(index=prices.index, columns=prices.columns, dtype=float)
    
    # Need VIX from context
    if features is None or "context" not in features or features["context"] is None:
        return out
    ctx = features["context"]
    if "vix" not in ctx.columns:
        return out
    
    vix = ctx["vix"].reindex(prices.index).ffill()
    
    # Prior hour returns (close-to-close)
    ret = prices.pct_change(1)
    
    vix_base = params.get("vix_base", 20)
    quintile = params.get("quintile", 0.2)
    min_vix = params.get("min_vix", 10)
    
    # Process each bar
    for i in range(1, len(prices)):
        ts = prices.index[i]
        
        # Current VIX (observed at bar close, used for next bar)
        vix_val = vix.iloc[i-1] if i-1 < len(vix) else np.nan
        if pd.isna(vix_val) or vix_val < min_vix:
            continue
        
        # Prior hour returns for ranking
        ret_row = ret.iloc[i-1]
        valid = ret_row.dropna()
        if len(valid) < 10:  # Need enough stocks
            continue
        
        # Cross-sectional ranks
        ranks = valid.rank(method="first")
        n = len(valid)
        n_long = max(1, int(np.ceil(n * quintile)))
        n_short = max(1, int(np.ceil(n * quintile)))
        
        # Long bottom quintile (lowest returns), short top quintile (highest returns)
        long_names = ranks.nsmallest(n_long).index
        short_names = ranks.nlargest(n_short).index
        
        # Dollar-neutral weights: equal weight within each leg
        w = pd.Series(0.0, index=prices.columns)
        w[long_names] = 1.0 / n_long
        w[short_names] = -1.0 / n_short
        
        # VIX scaling: leverage = min(1.0, VIX / vix_base)
        leverage = min(1.0, vix_val / vix_base)
        w = w * leverage
        
        # Cap gross leverage at 1.0 per row (already satisfied by construction)
        gross = w.abs().sum()
        if gross > 1.0 + 1e-10:
            w = w / gross
        
        out.iloc[i] = w
    
    return out
