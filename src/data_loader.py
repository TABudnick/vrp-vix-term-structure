"""Cached loaders for Cboe spot volatility indices, monthly VX futures, and Yahoo benchmarks."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from src.config import (
    BENCHMARK_TICKERS,
    CBOE_INDEX_URLS,
    CBOE_VX_BASE_URL,
    HTTP_HEADERS,
    RAW_DIR,
    RAW_INDEX_DIR,
    RAW_VX_DIR,
    SPX_OHLC_START_DATE,
    START_DATE,
)

logger = logging.getLogger(__name__)


def compute_nominal_vx_expiry(year: int, month: int) -> pd.Timestamp:
    """
    Compute the nominal Cboe monthly VIX futures expiration date: the Wednesday
    30 calendar days prior to the third Friday of the following calendar month.
    """
    next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
    first_of_next = pd.Timestamp(year=next_year, month=next_month, day=1)
    days_to_first_friday = (4 - first_of_next.weekday()) % 7
    third_friday = first_of_next + pd.Timedelta(days=days_to_first_friday + 14)
    return third_friday - pd.Timedelta(days=30)


def fetch_cboe_spot_indices(
    url_map: Dict[str, str] = CBOE_INDEX_URLS,
    cache_dir: Path = RAW_INDEX_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download or load cached Cboe daily spot volatility index CSVs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(HTTP_HEADERS)
    series_list: List[pd.Series] = []

    for symbol, url in url_map.items():
        cache_path = cache_dir / f"{symbol}_History.csv"
        if force_refresh or not cache_path.exists():
            logger.info("Downloading Cboe spot index: %s", symbol)
            resp = session.get(url, timeout=20)
            resp.raise_for_status()
            cache_path.write_bytes(resp.content)

        raw = pd.read_csv(cache_path)
        raw.columns = [c.strip().upper() for c in raw.columns]

        date_col = "DATE"
        if "CLOSE" in raw.columns:
            val_col = "CLOSE"
        elif symbol in raw.columns:
            val_col = symbol
        else:
            raise ValueError(f"Unexpected columns in {symbol} CSV: {raw.columns.tolist()}")

        s = (
            raw[[date_col, val_col]]
            .assign(trade_date=lambda df: pd.to_datetime(df[date_col]))
            .dropna(subset=["trade_date"])
            .drop_duplicates(subset=["trade_date"], keep="last")
            .set_index("trade_date")[val_col]
            .pipe(pd.to_numeric, errors="coerce")
            .rename(symbol)
            .sort_index()
        )
        series_list.append(s.where(s > 0))

    spot_df = pd.concat(series_list, axis=1).sort_index()
    spot_df.index.name = "trade_date"
    return spot_df


def fetch_cboe_vx_futures(
    start_year: int,
    end_year: int,
    cache_dir: Path = RAW_VX_DIR,
    refresh_active: bool = False,
    request_pause_sec: float = 0.08,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download and concatenate monthly Cboe VIX futures contract CSVs between
    `start_year` and `end_year`, probing [0, -1, -2] days for Cboe holiday shifts.
    Expired contracts are served directly from disk cache when present.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(HTTP_HEADERS)
    today = pd.Timestamp.today().normalize()

    contract_frames: List[pd.DataFrame] = []
    manifest_records: List[Dict] = []

    rename_map = {
        "Trade Date": "trade_date",
        "Futures": "contract_code",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Settle": "settle",
        "Change": "change",
        "Total Volume": "volume",
        "EFP": "efp",
        "Open Interest": "open_interest",
    }

    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            nominal_exp = compute_nominal_vx_expiry(year, month)
            resolved_path: Optional[Path] = None
            resolved_exp: Optional[pd.Timestamp] = None
            shift_days: Optional[int] = None

            # 1) Check local disk cache across nominal & holiday-shifted dates
            for offset in (0, -1, -2):
                cand_exp = nominal_exp + pd.Timedelta(days=offset)
                cand_path = cache_dir / f"VX_{cand_exp.strftime('%Y-%m-%d')}.csv"
                if cand_path.exists():
                    if not (refresh_active and cand_exp >= today):
                        resolved_path = cand_path
                        resolved_exp = cand_exp
                        shift_days = offset
                        break

            # 2) Query Cboe CDN only if uncached or refreshing active contract
            if resolved_path is None:
                for offset in (0, -1, -2):
                    cand_exp = nominal_exp + pd.Timedelta(days=offset)
                    exp_str = cand_exp.strftime("%Y-%m-%d")
                    url = CBOE_VX_BASE_URL.format(expiry=exp_str)
                    try:
                        resp = session.get(url, timeout=15)
                        if resp.status_code == 200 and b"Trade Date" in resp.content[:200]:
                            cand_path = cache_dir / f"VX_{exp_str}.csv"
                            cand_path.write_bytes(resp.content)
                            resolved_path = cand_path
                            resolved_exp = cand_exp
                            shift_days = offset
                            time.sleep(request_pause_sec)
                            break
                    except requests.RequestException as exc:
                        logger.warning("Network error probing %s: %s", url, exc)

            if resolved_path is None or resolved_exp is None:
                manifest_records.append(
                    {
                        "contract_ym": f"{year}-{month:02d}",
                        "nominal_expiry": nominal_exp,
                        "resolved_expiry": pd.NaT,
                        "holiday_shift_days": np.nan,
                        "status": "NOT_FOUND",
                        "rows": 0,
                    }
                )
                continue

            df = pd.read_csv(resolved_path)
            df.columns = [c.strip() for c in df.columns]
            df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            df["expiry"] = resolved_exp

            for col in ("open", "high", "low", "close", "settle", "change", "volume", "efp", "open_interest"):
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            contract_frames.append(df)
            manifest_records.append(
                {
                    "contract_ym": f"{year}-{month:02d}",
                    "nominal_expiry": nominal_exp,
                    "resolved_expiry": resolved_exp,
                    "holiday_shift_days": shift_days,
                    "status": "OK",
                    "rows": len(df),
                }
            )

    if not contract_frames:
        raise RuntimeError("No VX futures contracts were loaded from cache or Cboe CDN.")

    return pd.concat(contract_frames, ignore_index=True), pd.DataFrame(manifest_records)


def fetch_yfinance_benchmarks(
    ticker_map: Dict[str, str] = BENCHMARK_TICKERS,
    start_date: str = START_DATE,
    cache_path: Optional[Path] = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download adjusted closing prices for equity and VIX ETP benchmarks via yfinance."""
    if cache_path is not None and cache_path.exists() and not force_refresh:
        return pd.read_parquet(cache_path)

    tickers = list(ticker_map.values())
    raw = yf.download(tickers=tickers, start=start_date, auto_adjust=True, progress=False, threads=True)
    if isinstance(raw.columns, pd.MultiIndex):
        close_df = raw["Close"].copy()
    else:
        close_df = raw[["Close"]].copy()
        close_df.columns = tickers

    inv_map = {v: k for k, v in ticker_map.items()}
    close_df = close_df.rename(columns=inv_map)
    close_df.index = pd.to_datetime(close_df.index).tz_localize(None)
    close_df.index.name = "trade_date"
    close_df = close_df.sort_index()

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        close_df.to_parquet(cache_path)
    return close_df


def fetch_spx_ohlc(
    cache_path: Path = RAW_DIR / "spx_ohlc.parquet",
    start_date: str = SPX_OHLC_START_DATE,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download and cache S&P 500 (^GSPC) daily OHLC bars with envelope hygiene."""
    if cache_path.exists() and not force_refresh:
        ohlc = pd.read_parquet(cache_path)
    else:
        raw = yf.download("^GSPC", start=start_date, auto_adjust=False, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        ohlc = raw[["Open", "High", "Low", "Close"]].copy()
        ohlc.columns = ["open", "high", "low", "close"]
        ohlc.index = pd.to_datetime(ohlc.index).tz_localize(None)
        ohlc.index.name = "trade_date"
        ohlc = ohlc.dropna().sort_index()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        ohlc.to_parquet(cache_path)

    ohlc["high"] = ohlc[["open", "high", "close"]].max(axis=1)
    ohlc["low"] = ohlc[["open", "low", "close"]].min(axis=1)
    return ohlc
