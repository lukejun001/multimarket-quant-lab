"""The lab's current working settings, from `lab.toml` at the repository root (missing file or key = the default).

    from mqlab import settings
    settings.get("research", "horizon")        # "intraday" | "daily" | "any"

An environment variable overrides a key for one run: MQLAB_<SECTION>_<KEY>, e.g. MQLAB_RESEARCH_HORIZON=any.
"""
from __future__ import annotations

import os
import tomllib
from typing import Any

from mqlab.paths import REPO_ROOT

DEFAULTS: dict[str, dict[str, Any]] = {
    "research": {"horizon": "any", "testable_only": False, "novelty_similarity": 0.60, "novelty_llm_check": True,
                 # The scheduled research run: ideas per hourly run, and how many may be judged in one UTC day. Without lab.toml: one run a day.
                 "ideas_per_run": 3, "max_ideas_per_day": 3, "free_models": ["nvidia:nvidia/nemotron-3-ultra-550b-a55b"],
                 # How many of the open universes each proposal is offered (0 = all of them), drawn towards the least-researched.
                 "universes_per_round": 0,
                 # A universe is closed to new ideas when a round trip costs more than this share of a typical bar's move (0 = no limit).
                 "max_cost_to_move": 0.0,
                 # Generated code that would spend more than this share of equity a year on fees and spreads is sent back to its
                 # author before it is backtested (0 = no limit).
                 "max_cost_per_year": 0.0},
    # Venues (adapter ids) the account holder cannot open an account at: nothing is proposed or promoted there.
    "access": {"closed_venues": []},
    "forward": {"schedule_minutes": 60, "min_marks": 20},
    # Where trades would be placed and how big the account is. Without lab.toml: the generic assumptions the lab started with.
    "costs": {"us_equities": "ibkr_fixed", "crypto_spot": "binance", "account_size": 1_000_000.0},
}
HORIZONS = ("intraday", "daily", "any")
SECONDS_PER_DAY = 86400
BAR_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "8h": 28800, "1d": 86400, "1w": 604800}


def load() -> dict[str, dict[str, Any]]:
    path = REPO_ROOT / "lab.toml"
    data = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    out = {section: {**values, **(data.get(section) or {})} for section, values in DEFAULTS.items()}
    if "daily_ideas" in (data.get("research") or {}) and "ideas_per_run" not in data["research"]:      # the setting's name before 2026-12-04
        out["research"]["ideas_per_run"] = int(data["research"]["daily_ideas"])
    for section, values in out.items():
        for key, default in values.items():
            raw = os.environ.get(f"MQLAB_{section}_{key}".upper())
            if raw is not None:
                values[key] = (raw.lower() in ("1", "true", "yes") if isinstance(default, bool)
                               else [x for x in raw.split(",") if x] if isinstance(default, list) else type(default)(raw))
    if out["costs"]["account_size"] <= 0:
        raise ValueError(f"lab.toml: costs.account_size must be positive, not {out['costs']['account_size']!r}")
    if out["research"]["horizon"] not in HORIZONS:
        raise ValueError(f"lab.toml: research.horizon must be one of {HORIZONS}, not {out['research']['horizon']!r}")
    return out


def get(section: str, key: str) -> Any:
    return load()[section][key]


def closed_to_owner(instruments) -> list[str]:
    """Which entries of `[access] closed_venues` these instrument ids fall under. An entry is an adapter id ("deribit":
    everything there) or a pattern on the whole instrument id ("okx:*-SWAP": only that venue's perpetual swaps)."""
    from fnmatch import fnmatchcase
    hit = set()
    for entry in get("access", "closed_venues"):
        for instrument in instruments:
            if (fnmatchcase(str(instrument), entry) if ":" in entry else str(instrument).split(":", 1)[0] == entry):
                hit.add(entry)
    return sorted(hit)


def horizon_allows(interval: str, horizon: str | None = None) -> bool:
    """Whether bars of `interval` belong to the horizon (an unknown interval belongs only to "any")."""
    horizon = horizon or get("research", "horizon")
    seconds = BAR_SECONDS.get(interval)
    if horizon == "any":
        return True
    if seconds is None:
        return False
    return seconds < SECONDS_PER_DAY if horizon == "intraday" else seconds == SECONDS_PER_DAY


def max_holding_bars(interval: str, horizon: str | None = None) -> float | None:
    """The longest average holding period, in bars, that still counts as the horizon: one day for day trading."""
    seconds = BAR_SECONDS.get(interval)
    if (horizon or get("research", "horizon")) != "intraday" or not seconds or seconds >= SECONDS_PER_DAY:
        return None
    return SECONDS_PER_DAY / seconds
