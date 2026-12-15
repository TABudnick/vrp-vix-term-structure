"""Black-76 European futures option pricer and rolling OTM VIX call tail-hedge modules."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import TRADING_DAYS_PER_YEAR


def black76_option_price(
    F: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
) -> Tuple[float, float, float]:
    """
    Price a European option on a futures contract using the Black-76 model.

    Returns
    -------
    price, delta, vega : tuple[float, float, float]
        Option price (VIX points), futures delta, and vega (per +1.00 vol change).
    """
    if option_type not in ("call", "put"):
        raise ValueError(f"Invalid option_type: {option_type!r}. Expected 'call' or 'put'.")

    disc = float(np.exp(-r * max(T, 0.0)))
    if T <= 1e-8 or sigma <= 1e-8 or F <= 0.0:
        intrinsic = max(F - K, 0.0) if option_type == "call" else max(K - F, 0.0)
        delta = (1.0 if F > K else 0.0) if option_type == "call" else (-1.0 if F < K else 0.0)
        return disc * intrinsic, disc * delta, 0.0

    sqrt_T = float(np.sqrt(T))
    vol_sqrt_T = sigma * sqrt_T
    d1 = (np.log(F / K) + 0.5 * (sigma ** 2) * T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T

    nd1 = float(norm.cdf(d1))
    nd2 = float(norm.cdf(d2))
    pdf_d1 = float(norm.pdf(d1))
    vega = disc * F * pdf_d1 * sqrt_T

    if option_type == "call":
        price = disc * (F * nd1 - K * nd2)
        delta = disc * nd1
    else:
        price = disc * (K * (1.0 - nd2) - F * (1.0 - nd1))
        delta = -disc * (1.0 - nd1)

    return float(max(price, 0.0)), float(delta), float(vega)


def simulate_rolling_otm_vix_call_overlay(
    df: pd.DataFrame,
    settle_lookup: Dict[Tuple[pd.Timestamp, pd.Timestamp], float],
    target_w_cm30: pd.Series,
    exec_lag: int = 1,
    moneyness: float = 1.45,
    hedge_coverage: float = 1.00,
    roll_dte_threshold: int = 7,
    skew_mult: float = 1.15,
    opt_half_spread_pct: float = 0.05,
    opt_min_half_spread_pts: float = 0.05,
    cost_stress_mult: float = 1.0,
) -> pd.DataFrame:
    """
    Baseline static rolling monthly OTM VIX call overlay (Notebook 03 S4).
    Opens a call on VX2 and holds until DTE <= `roll_dte_threshold` without
    intra-month delta monetization or dynamic de-leveraging trims.
    """
    return _run_vix_call_overlay_core(
        df=df,
        settle_lookup=settle_lookup,
        target_w_cm30=target_w_cm30,
        exec_lag=exec_lag,
        moneyness=moneyness,
        hedge_coverage=hedge_coverage,
        delta_monetize=None,
        overhedge_trim_mult=None,
        roll_dte_threshold=roll_dte_threshold,
        skew_mult=skew_mult,
        opt_half_spread_pct=opt_half_spread_pct,
        opt_min_half_spread_pts=opt_min_half_spread_pts,
        cost_stress_mult=cost_stress_mult,
    )


def simulate_monetized_vix_call_overlay(
    df: pd.DataFrame,
    settle_lookup: Dict[Tuple[pd.Timestamp, pd.Timestamp], float],
    target_w_cm30: pd.Series,
    exec_lag: int = 1,
    moneyness: float = 1.85,
    hedge_coverage: float = 1.00,
    delta_monetize: float = 0.50,
    overhedge_trim_mult: float = 1.25,
    roll_dte_threshold: int = 7,
    skew_mult: float = 1.15,
    opt_half_spread_pct: float = 0.05,
    opt_min_half_spread_pts: float = 0.05,
    cost_stress_mult: float = 1.0,
) -> pd.DataFrame:
    """
    Institutional monetized Black-76 OTM VIX call overlay (Notebook 04 S4v2).
    Adds two causal risk controls over the static baseline:
        1. Active Delta Monetization (closes & rolls up when call delta >= `delta_monetize`).
        2. Dynamic De-leveraging Trim (trims excess calls if S1 de-levers so coverage
           exceeds `overhedge_trim_mult * hedge_coverage`).
    """
    return _run_vix_call_overlay_core(
        df=df,
        settle_lookup=settle_lookup,
        target_w_cm30=target_w_cm30,
        exec_lag=exec_lag,
        moneyness=moneyness,
        hedge_coverage=hedge_coverage,
        delta_monetize=delta_monetize,
        overhedge_trim_mult=overhedge_trim_mult,
        roll_dte_threshold=roll_dte_threshold,
        skew_mult=skew_mult,
        opt_half_spread_pct=opt_half_spread_pct,
        opt_min_half_spread_pts=opt_min_half_spread_pts,
        cost_stress_mult=cost_stress_mult,
    )


def _run_vix_call_overlay_core(
    df: pd.DataFrame,
    settle_lookup: Dict[Tuple[pd.Timestamp, pd.Timestamp], float],
    target_w_cm30: pd.Series,
    exec_lag: int,
    moneyness: float,
    hedge_coverage: float,
    delta_monetize: float | None,
    overhedge_trim_mult: float | None,
    roll_dte_threshold: int,
    skew_mult: float,
    opt_half_spread_pct: float,
    opt_min_half_spread_pts: float,
    cost_stress_mult: float,
) -> pd.DataFrame:
    if exec_lag < 1:
        raise ValueError("exec_lag must be >= 1.")

    rf_series = (
        (df["bil_ret"].rolling(63, min_periods=5).mean() * TRADING_DAYS_PER_YEAR)
        .clip(lower=0.0, upper=0.10)
        .fillna(0.01)
    )
    vvix_clean = df["VVIX"].ffill().fillna(90.0)

    # Strictly causal target short notional that will be held tomorrow (day t+1):
    # held_w[t+1] = target_w[t + 1 - exec_lag] = target_w.shift(exec_lag - 1)[t]
    next_short_abs = target_w_cm30.reindex(df.index).shift(exec_lag - 1).abs().fillna(0.0)

    dates = df.index
    n = len(dates)

    mtm_pnl = np.zeros(n)
    opt_cost = np.zeros(n)
    cash_drag = np.zeros(n)
    opt_mv = np.zeros(n)
    active_k_arr = np.full(n, np.nan)
    active_delta_arr = np.full(n, np.nan)

    n_rolls = 0
    n_monetizations = 0
    n_trims = 0
    n_fallbacks = 0

    active_expiry: pd.Timestamp | None = None
    active_K: float = np.nan
    n_calls: float = 0.0
    prev_mid: float = 0.0

    def _half_spread(mid_px: float) -> float:
        return max(opt_half_spread_pct * mid_px, opt_min_half_spread_pts) * cost_stress_mult

    for i in range(n):
        dt = dates[i]
        r_t = float(rf_series.iloc[i])
        sigma_t = float(np.clip(skew_mult * (vvix_clean.iloc[i] / 100.0), 0.35, 2.50))

        # 1. Mark-to-market overnight option position at close(t)
        if active_expiry is not None and n_calls > 0.0:
            dte_t = int((active_expiry - dt).days)
            F_t = settle_lookup.get((dt, active_expiry), np.nan)
            if np.isnan(F_t) or dte_t <= 0:
                n_fallbacks += 1
                F_t = float(df["VIX"].iloc[i])
                T_t = 0.0
            else:
                T_t = dte_t / 365.0

            c_mid_t, delta_t, _ = black76_option_price(F_t, active_K, T_t, r_t, sigma_t, "call")
            mtm_pnl[i] = n_calls * (c_mid_t - prev_mid)
            cash_drag[i] = (n_calls * prev_mid) * float(df["bil_ret"].iloc[i])
            opt_mv[i] = n_calls * c_mid_t
            active_k_arr[i] = active_K
            active_delta_arr[i] = delta_t
            prev_mid = c_mid_t
        else:
            dte_t = -1
            F_t = float(df["VX2"].iloc[i])
            c_mid_t = 0.0
            delta_t = 0.0

        # 2. End-of-day roll, monetization, or trim decisions for tomorrow
        des_short = float(next_short_abs.iloc[i])
        monetize_hit = (
            (delta_monetize is not None)
            and (active_expiry is not None)
            and (delta_t >= delta_monetize)
        )
        expiry_hit = (active_expiry is not None) and (dte_t <= roll_dte_threshold)
        exit_all = (active_expiry is not None) and (des_short <= 1e-8)

        if exit_all or expiry_hit or monetize_hit:
            opt_cost[i] += n_calls * _half_spread(c_mid_t)
            if monetize_hit:
                n_monetizations += 1
            active_expiry = None
            active_K = np.nan
            n_calls = 0.0
            prev_mid = 0.0

        elif (
            overhedge_trim_mult is not None
            and active_expiry is not None
            and n_calls > 0.0
            and F_t > 0.0
        ):
            target_n_now = hedge_coverage * des_short / F_t
            if n_calls > overhedge_trim_mult * target_n_now:
                trim_qty = n_calls - target_n_now
                opt_cost[i] += trim_qty * _half_spread(c_mid_t)
                n_calls = target_n_now
                n_trims += 1

        if active_expiry is None and des_short > 1e-8:
            vx2_exp = df["VX2_expiry"].iloc[i]
            F_new = float(df["VX2"].iloc[i])
            dte_new = int(df["VX2_dte"].iloc[i])
            if pd.notna(vx2_exp) and np.isfinite(F_new) and F_new > 0.0 and dte_new > roll_dte_threshold:
                K_new = float(np.round((moneyness * F_new) * 2.0) / 2.0)
                c_new_mid, _, _ = black76_option_price(F_new, K_new, dte_new / 365.0, r_t, sigma_t, "call")
                n_new = hedge_coverage * des_short / F_new
                opt_cost[i] += n_new * _half_spread(c_new_mid)
                active_expiry = pd.Timestamp(vx2_exp)
                active_K = K_new
                n_calls = n_new
                prev_mid = c_new_mid
                n_rolls += 1

    out = pd.DataFrame(
        {
            "opt_mtm_pnl": mtm_pnl,
            "opt_cost": opt_cost,
            "opt_cash_drag": cash_drag,
            "opt_net_pnl": mtm_pnl - opt_cost - cash_drag,
            "opt_market_value": opt_mv,
            "opt_strike": active_k_arr,
            "opt_delta": active_delta_arr,
        },
        index=dates,
    )
    out.attrs["n_rolls"] = n_rolls
    out.attrs["n_monetizations"] = n_monetizations
    out.attrs["n_trims"] = n_trims
    out.attrs["n_fallbacks"] = n_fallbacks
    return out
