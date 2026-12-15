"""Centralized paths, data endpoints, IS/OOS splits, and frozen strategy parameters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import pandas as pd

# -------------------------------------------------------------------------
# Directory Layout (anchored to repository root)
# -------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_INDEX_DIR = RAW_DIR / "cboe_indices"
RAW_VX_DIR = RAW_DIR / "vx_futures"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# -------------------------------------------------------------------------
# Global Research Calendar & Strict IS / OOS Split
# -------------------------------------------------------------------------
START_DATE = "2013-01-01"
SPX_OHLC_START_DATE = "2012-06-01"
CONTRACT_START_YEAR = 2013
CONTRACT_END_YEAR = 2027
MAX_MATURITY_RANK = 6

IS_END_DATE = pd.Timestamp("2021-12-31")
OOS_START_DATE = pd.Timestamp("2022-01-01")
CFE_4PM_ALIGN_DATE = pd.Timestamp("2020-10-26")  # CFE moved VX settle from 4:15 PM to 4:00 PM ET
TRADING_DAYS_PER_YEAR = 252.0

# -------------------------------------------------------------------------
# Data Sources & Endpoints
# -------------------------------------------------------------------------
CBOE_INDEX_URLS: Dict[str, str] = {
    "VIX9D": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX9D_History.csv",
    "VIX":   "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
    "VIX3M": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
    "VIX6M": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX6M_History.csv",
    "VVIX":  "https://cdn.cboe.com/api/global/us_indices/daily_prices/VVIX_History.csv",
}

CBOE_VX_BASE_URL = (
    "https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_{expiry}.csv"
)

BENCHMARK_TICKERS: Dict[str, str] = {
    "SPX":  "^GSPC",
    "SPY":  "SPY",
    "SVXY": "SVXY",
    "VIXY": "VIXY",
    "VIXM": "VIXM",
    "BIL":  "BIL",
}

HTTP_HEADERS: Dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}


@dataclass(frozen=True)
class BacktestConfig:
    """Frozen ex-ante portfolio sizing and modeled CFE execution cost parameters."""

    target_vol: float = 0.10
    max_short_cm30_notional: float = 0.35
    max_cal_gross_notional: float = 1.50
    min_cm30_vol_floor: float = 0.30
    min_cal_vol_floor: float = 0.06
    cfe_fee_per_contract_usd: float = 2.00
    vx_multiplier: float = 1000.0
    back_month_spread_mult: float = 1.50


DEFAULT_CONFIG = BacktestConfig()


def ensure_directories() -> None:
    """Create all local data and report directories if they do not exist."""
    for path in (RAW_INDEX_DIR, RAW_VX_DIR, PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)
