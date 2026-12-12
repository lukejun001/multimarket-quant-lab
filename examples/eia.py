"""Reproducible example — an EIA spot benchmark as a signal: WTI spot momentum on the oil ETF.

EIA spot prices cannot be traded, so the example uses one as an input: hold USO (Yahoo total-return prices and cost
model) while the WTI spot price is above its level 60 observations earlier, otherwise cash, 2010-2024. The spot
price is released to the rule two business days after its date. Compared with holding USO.

    python examples/eia.py           (needs EIA_API_KEY)
"""
import json

import pandas as pd

from mqlab import Lab

WINDOW = dict(start="2010-01-01", end="2025-01-01", interval="1d")


def main() -> dict:
    lab = Lab()
    data = lab.backtest_inputs(["yahoo:USO"], WINDOW["start"], WINDOW["end"], "1d")
    spot = lab.history("eia:WTI", "bars", "2009-06-01", WINDOW["end"])["close"]
    rising = (spot > spot.shift(60)).astype(float)                # decided on the spot series itself ...
    rising.index = rising.index + pd.offsets.BDay(2)              # ... and released when the lab could know it
    rising = rising[~rising.index.duplicated(keep="last")]
    known = rising.reindex(data.prices.index.union(rising.index)).ffill().reindex(data.prices.index).fillna(0.0)
    trend = data.run(pd.DataFrame({"yahoo:USO": known}), "wti_spot_momentum", {"lookback": 60, "release_lag": "2 business days"})
    hold = lab.backtest("buy_and_hold", ["yahoo:USO"], **WINDOW)
    keys = ("total_return", "cagr", "sharpe", "max_drawdown")
    return {"market": "commodity (signal input) on etf", "engines": [trend.engine], "fidelity": trend.fidelity, "window": WINDOW,
            "n_trades": trend.n_trades, "metrics": trend.metrics, "costs": trend.costs,
            "wti_spot_momentum_net": {k: trend.metrics[k] for k in keys}, "uso_buy_and_hold_net": {k: hold.metrics[k] for k in keys},
            "spot_rows": int(spot.notna().sum()), "lowest_spot_price": float(spot.min())}


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
