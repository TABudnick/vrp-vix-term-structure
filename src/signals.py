"""Strictly causal realized volatility estimators, VRP signals, and curve-spread features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TRADING_DAYS_PER_YEAR
from src.curve_builder import build_rolled_sleeve_returns


def compute_realized_vol_suite(ohlc: pd.DataFrame) -> pd.DataFrame:
    """
    Compute strictly causal trailing annualized realized volatility (in VIX-like
    percentage points) using Close-to-Close (variance-swap convention), Parkinson,
    Yang-Zhang (OHLC + overnight gap), and a HAR-style multi-horizon variance blend.
    """
    df = ohlc.copy()
    ann = TRADING_DAYS_PER_YEAR

    log_ret = np.log(df["close"] / df["close"].shift(1))
    o_ret = np.log(df["open"] / df["close"].shift(1))
    c_ret = np.log(df["close"] / df["open"])
    hl_log = np.log(df["high"] / df["low"])

    rs_daily = (
        np.log(df["high"] / df["close"]) * np.log(df["high"] / df["open"])
        + np.log(df["low"] / df["close"]) * np.log(df["low"] / df["open"])
    ).clip(lower=0.0)

    out = pd.DataFrame(index=df.index)
    out["spx_log_ret"] = log_ret

    for w in (5, 10, 21, 63):
        rv_var = (log_ret ** 2).rolling(window=w, min_periods=w).mean() * ann
        out[f"rv_cc_{w}d"] = np.sqrt(rv_var) * 100.0

    park_var_21 = (hl_log ** 2).rolling(window=21, min_periods=21).mean() * (ann / (4.0 * np.log(2.0)))
    out["rv_park_21d"] = np.sqrt(park_var_21) * 100.0

    for w in (10, 21):
        k = 0.34 / (1.34 + (w + 1.0) / (w - 1.0))
        var_o = o_ret.rolling(window=w, min_periods=w).var(ddof=1)
        var_c = c_ret.rolling(window=w, min_periods=w).var(ddof=1)
        var_rs = rs_daily.rolling(window=w, min_periods=w).mean()
        yz_var = (var_o + k * var_c + (1.0 - k) * var_rs).clip(lower=0.0) * ann
        out[f"rv_yz_{w}d"] = np.sqrt(yz_var) * 100.0

    har_var = (
        0.20 * (out["rv_cc_5d"] / 100.0) ** 2
        + 0.50 * (out["rv_cc_21d"] / 100.0) ** 2
        + 0.30 * (out["rv_cc_63d"] / 100.0) ** 2
    )
    out["rv_har_blend"] = np.sqrt(har_var) * 100.0
    return out


def build_causal_signal_panel(
    panel: pd.DataFrame,
    spx_ohlc_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Construct the strictly causal (ex-ante) VRP, term-structure, and vol-of-vol
    feature panel. Every feature at trade_date `t` uses only data <= close `t`.
    """
    rv = compute_realized_vol_suite(spx_ohlc_df)
    df = panel.join(rv, how="left").copy()

    # Variance-space quantities
    df["iv_var"] = (df["VIX"] / 100.0) ** 2
    df["iv3m_var"] = (df["VIX3M"] / 100.0) ** 2
    df["rv_cc_21d_var"] = (df["rv_cc_21d"] / 100.0) ** 2
    df["rv_yz_21d_var"] = (df["rv_yz_21d"] / 100.0) ** 2
    df["rv_har_var"] = (df["rv_har_blend"] / 100.0) ** 2

    # Ex-ante VRP signals (volatility & variance space)
    df["vrp_vol_cc21"] = df["VIX"] - df["rv_cc_21d"]
    df["vrp_vol_yz21"] = df["VIX"] - df["rv_yz_21d"]
    df["vrp_vol_har"] = df["VIX"] - df["rv_har_blend"]
    df["vrp_ratio_cc21"] = df["VIX"] / df["rv_cc_21d"]
    df["vrp_ratio_yz21"] = df["VIX"] / df["rv_yz_21d"]

    df["vrp_var_cc21_bps"] = (df["iv_var"] - df["rv_cc_21d_var"]) * 1e4
    df["vrp_var_yz21_bps"] = (df["iv_var"] - df["rv_yz_21d_var"]) * 1e4
    df["vrp_var_har_bps"] = (df["iv_var"] - df["rv_har_var"]) * 1e4
    df["vrp_var_rel_yz21"] = (df["iv_var"] - df["rv_yz_21d_var"]) / df["iv_var"]

    # Term-structure slope & carry signals
    df["spot_var_ratio_1m3m"] = df["iv_var"] / df["iv3m_var"]
    df["vx1_daily_roll_pct"] = (df["VX1"] - df["VIX"]) / (df["VIX"] * df["VX1_dte"])
    df["cm30_spot_basis_pct"] = (df["VX_CM30_level"] / df["VIX"]) - 1.0
    df["m1_m2_slope_chg_5d"] = df["m1_m2_slope_30d"] - df["m1_m2_slope_30d"].shift(5)
    df["vix_vix3m_chg_5d"] = df["vix_vix3m_ratio"] - df["vix_vix3m_ratio"].shift(5)

    # Vol-of-vol & trailing futures volatility
    df["vvix_pct_252d"] = df["VVIX"].rolling(window=252, min_periods=63).rank(pct=True)
    df["vix_pct_252d"] = df["VIX"].rolling(window=252, min_periods=63).rank(pct=True)
    df["vix_chg_5d_pct"] = df["VIX"].pct_change(5, fill_method=None)
    df["cm30_rvol_21d"] = df["cm30_excess_ret"].rolling(21, min_periods=15).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    df["cm30_rvol_63d"] = df["cm30_excess_ret"].rolling(63, min_periods=30).std() * np.sqrt(TRADING_DAYS_PER_YEAR)

    return df


def attach_curve_sleeves_and_hedge_ratio(
    signal_panel: pd.DataFrame,
    tradable_vx_df: pd.DataFrame,
    hedge_window: int = 126,
) -> pd.DataFrame:
    """
    Attach contract-matched CM60/CM120 sleeves and strictly causal rolling
    minimum-variance hedge ratio h*(t) for the Short CM30 / Long CM120 calendar spread.
    """
    df = signal_panel.copy()
    df["cm60_excess_ret"] = build_rolled_sleeve_returns(df, tradable_vx_df, 2, 3)
    df["cm120_excess_ret"] = build_rolled_sleeve_returns(df, tradable_vx_df, 4, 5)

    cov_30_120 = df["cm30_excess_ret"].rolling(hedge_window, min_periods=63).cov(df["cm120_excess_ret"])
    var_120 = df["cm120_excess_ret"].rolling(hedge_window, min_periods=63).var()
    df["hedge_ratio_cm30_cm120"] = (cov_30_120 / var_120).clip(lower=0.8, upper=3.0)

    h_lag = df["hedge_ratio_cm30_cm120"].shift(1)
    df["cal_short30_long120_raw_ret"] = -df["cm30_excess_ret"] + h_lag * df["cm120_excess_ret"]
    df["cal_short30_long120_gross1x_ret"] = df["cal_short30_long120_raw_ret"] / (1.0 + h_lag)
    return df
