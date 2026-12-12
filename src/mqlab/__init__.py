"""mqlab — multi-market quantitative research and backtesting lab. Research, backtest and paper trading only."""
import sys

if sys.version_info < (3, 11):      # checked before anything else is imported: older versions fail on `import tomllib`
    _TOO_OLD = (f"mqlab needs Python 3.11 or newer; this is Python {sys.version.split()[0]}. Install a newer Python and "
                "create a new virtual environment with it (for example: python3.12 -m venv .venv).")
    _argv0 = sys.argv[0] if sys.argv else ""
    if _argv0 == "-m" or _argv0.replace("\\", "/").rsplit("/", 1)[-1].split(".")[0] == "mqlab":
        raise SystemExit(_TOO_OLD)  # the command line: one sentence, no traceback
    raise ImportError(_TOO_OLD)

from mqlab.api import Lab  # noqa: E402
from mqlab.costs import CostModel  # noqa: E402
from mqlab.safety import LIVE_TRADING_ENABLED  # noqa: E402
from mqlab.types import DataKind, Instrument, MarketType  # noqa: E402

__version__ = "0.1.0"
__all__ = ["Lab", "CostModel", "DataKind", "Instrument", "MarketType", "LIVE_TRADING_ENABLED", "__version__"]
