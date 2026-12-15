"""Multi-leg VIX futures backtesting engine, spread-book calendar roll, and analytics."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from src.config import BacktestConfig, DEFAULT_CONFIG, TRADING_DAYS_PER_YEAR


def compute_daily_roll_fraction(df: pd.DataFrame) -> pd.Series:
    """
    Compute exact daily roll fraction out of near contract into far contract,
    preventing phantom 100% turnover spikes on expiration Wednesdays when VX2
    is relabeled as VX1.
    """
    prev_expiry = df["VX1_expiry"].shift(1)
    is_roll_switch = prev_expiry.notna() & (df["VX1_expiry"] != prev_expiry)
    normal_step = (df["w1_eod"].shift(1) - df["w1_eod"]).clip(lower=0.0)
    switch_step = (1.0 - df["w1_eod"]).clip(lower=0.0)
    roll_frac = np.where(is_roll_switch, switch_step, normal_step)
    return pd.Series(roll_frac, index=df.index).fillna(0.0)


def compute_regime_cost_rate(
    df: pd.DataFrame,
    price_col: str,
    cfg: BacktestConfig = DEFAULT_CONFIG,
    spread_mult: float = 1.0,
    cost_stress_mult: float = 1.0,
) -> pd.Series:
    """One-way execution cost rate (CFE fee + VIX-regime-dependent half-spread)."""
    vix = df["VIX"].ffill()
    half_spread_pts = np.select(
        [vix < 20.0, vix < 30.0],
        [0.025, 0.050],
        default=0.100,
    ) * spread_mult
    fee_pts = cfg.cfe_fee_per_contract_usd / cfg.vx_multiplier
    total_pts_one_way = (half_spread_pts + fee_pts) * cost_stress_mult
    contract_px = df[price_col].ffill().clip(lower=5.0)
    return pd.Series(total_pts_one_way / contract_px, index=df.index)


def estimate_conservative_vol(ret_series: pd.Series, vol_floor: float) -> pd.Series:
    """Causal volatility estimate taking max(21d_vol, 63d_vol) floored at `vol_floor`."""
    rv21 = ret_series.rolling(21, min_periods=15).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    rv63 = ret_series.rolling(63, min_periods=30).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    return np.maximum(rv21, rv63).clip(lower=vol_floor)


def build_strategy_target_weights(
    df: pd.DataFrame,
    cfg: BacktestConfig = DEFAULT_CONFIG,
) -> Dict[str, Tuple[pd.Series, pd.Series]]:
    """Construct strictly causal target notional weights (w_cm30, w_cm120) for S1-S3B."""
    zeros = pd.Series(0.0, index=df.index)

    vol_cm30 = estimate_conservative_vol(df["cm30_excess_ret"], cfg.min_cm30_vol_floor)
    vol_cal = estimate_conservative_vol(df["cal_short30_long120_gross1x_ret"], cfg.min_cal_vol_floor)

    base_cm30_size = (cfg.target_vol / vol_cm30).clip(upper=cfg.max_short_cm30_notional).fillna(0.0)
    base_cal_gross = (cfg.target_vol / vol_cal).clip(upper=cfg.max_cal_gross_notional).fillna(0.0)

    ready = df[["hedge_ratio_cm30_cm120", "vvix_pct_252d", "cm30_rvol_63d"]].notna().all(axis=1)
    base_cm30_size = base_cm30_size.where(ready, 0.0)
    base_cal_gross = base_cal_gross.where(ready, 0.0)

    # S1: Baseline Always-On Vol-Targeted Short CM30
    w30_s1 = -base_cm30_size

    # S2: Monotonic Contango + VVIX Stress Gate
    slope = df["m1_m2_slope_30d"]
    spot_ratio = df["vix_vix3m_ratio"]
    vvix_pct = df["vvix_pct_252d"]

    s2_mult = pd.Series(0.0, index=df.index)
    mild_contango = (slope > 0.0) & (spot_ratio < 1.00) & (vvix_pct < 0.90)
    strong_contango = (slope > 0.02) & (spot_ratio < 0.98) & (vvix_pct < 0.85)
    s2_mult = s2_mult.where(~mild_contango, 0.50)
    s2_mult = s2_mult.where(~strong_contango, 1.00)
    w30_s2 = -base_cm30_size * s2_mult

    # S3A: Unfiltered Beta-Hedged Calendar Spread (Short CM30 / Long h* CM120)
    h = df["hedge_ratio_cm30_cm120"].ffill().fillna(2.0)
    w30_s3a = -base_cal_gross / (1.0 + h)
    w120_s3a = base_cal_gross * h / (1.0 + h)

    # S3B: Regime-Gated Calendar Spread
    s3b_mult = pd.Series(0.50, index=df.index)
    s3b_mult = s3b_mult.where(~(slope > 0.0), 1.00)
    deep_stress = (slope <= -0.05) & (vvix_pct >= 0.85)
    s3b_mult = s3b_mult.where(~deep_stress, 0.00)
    w30_s3b = w30_s3a * s3b_mult
    w120_s3b = w120_s3a * s3b_mult

    return {
        "S1_Baseline_Short_CM30": (w30_s1, zeros),
        "S2_Regime_Short_CM30": (w30_s2, zeros),
        "S3A_RV_Calendar_Unfiltered": (w30_s3a, w120_s3a),
        "S3B_RV_Calendar_Regime": (w30_s3b, w120_s3b),
    }


def run_futures_backtest(
    df: pd.DataFrame,
    target_w_cm30: pd.Series,
    target_w_cm120: pd.Series | None = None,
    cfg: BacktestConfig = DEFAULT_CONFIG,
    exec_lag: int = 1,
    cost_stress_mult: float = 1.0,
) -> pd.DataFrame:
    """Simulate a collateralized multi-leg VIX futures strategy with strict lag & costs."""
    if exec_lag < 1:
        raise ValueError("exec_lag must be >= 1 to avoid lookahead bias.")

    w30_tgt = target_w_cm30.reindex(df.index).fillna(0.0)
    w120_tgt = (
        pd.Series(0.0, index=df.index)
        if target_w_cm120 is None
        else target_w_cm120.reindex(df.index).fillna(0.0)
    )

    held_w30 = w30_tgt.shift(exec_lag).fillna(0.0)
    held_w120 = w120_tgt.shift(exec_lag).fillna(0.0)

    gross_excess_ret = (
        held_w30 * df["cm30_excess_ret"].fillna(0.0)
        + held_w120 * df["cm120_excess_ret"].fillna(0.0)
    )
    gross_total_ret = df["bil_ret"] + gross_excess_ret

    roll_frac = compute_daily_roll_fraction(df)
    rebal_to_30 = (held_w30 - held_w30.shift(1).fillna(0.0)).abs()
    rebal_to_120 = (held_w120 - held_w120.shift(1).fillna(0.0)).abs()
    roll_to_30 = 2.0 * held_w30.abs() * roll_frac
    roll_to_120 = 2.0 * held_w120.abs() * roll_frac

    cost_rate_30 = compute_regime_cost_rate(
        df, "VX_CM30_level", cfg, spread_mult=1.0, cost_stress_mult=cost_stress_mult
    )
    cost_rate_120 = compute_regime_cost_rate(
        df, "VX4", cfg, spread_mult=cfg.back_month_spread_mult, cost_stress_mult=cost_stress_mult
    )

    cost_rebal = (
        rebal_to_30 * cost_rate_30.shift(1).bfill()
        + rebal_to_120 * cost_rate_120.shift(1).bfill()
    )
    cost_roll = roll_to_30 * cost_rate_30 + roll_to_120 * cost_rate_120
    total_cost = cost_rebal + cost_roll

    net_total_ret = gross_total_ret - total_cost
    return pd.DataFrame(
        {
            "held_w30": held_w30,
            "held_w120": held_w120,
            "gross_notional": held_w30.abs() + held_w120.abs(),
            "gross_total_ret": gross_total_ret,
            "cost_drag": total_cost,
            "net_total_ret": net_total_ret,
            "net_excess_ret": net_total_ret - df["bil_ret"],
            "turnover_rebal": rebal_to_30 + rebal_to_120,
            "turnover_roll": roll_to_30 + roll_to_120,
            "turnover_total": rebal_to_30 + rebal_to_120 + roll_to_30 + roll_to_120,
        },
        index=df.index,
    )


def run_monthly_spreadbook_calendar(
    df: pd.DataFrame,
    ret_lookup: Dict[Tuple[pd.Timestamp, pd.Timestamp], float],
    settle_lookup: Dict[Tuple[pd.Timestamp, pd.Timestamp], float],
    cfg: BacktestConfig = DEFAULT_CONFIG,
    roll_dte_threshold: int = 7,
    rebal_band: float = 0.15,
    cost_stress_mult: float = 1.0,
) -> pd.DataFrame:
    """
    Simulate the beta-hedged calendar spread using discrete monthly CFE
    inter-month spread-book rolls and a no-trade mid-month rebalance band (S3C).
    """
    vol_cal = estimate_conservative_vol(df["cal_short30_long120_gross1x_ret"], cfg.min_cal_vol_floor)
    ready = df[["hedge_ratio_cm30_cm120", "vvix_pct_252d", "cm30_rvol_63d"]].notna().all(axis=1)
    gross_tgt = (cfg.target_vol / vol_cal).clip(upper=cfg.max_cal_gross_notional).where(ready, 0.0).fillna(0.0)
    h_series = df["hedge_ratio_cm30_cm120"].ffill().fillna(2.0)

    tgt_w_near = -gross_tgt / (1.0 + h_series)
    tgt_w_far = gross_tgt * h_series / (1.0 + h_series)

    dates = df.index
    n = len(dates)
    gross_ex_ret = np.zeros(n)
    cost_arr = np.zeros(n)
    to_roll = np.zeros(n)
    to_rebal = np.zeros(n)
    held_near_arr = np.zeros(n)
    held_far_arr = np.zeros(n)
    n_monthly_rolls = 0
    n_band_rebals = 0

    active_near_exp: pd.Timestamp | None = None
    active_far_exp: pd.Timestamp | None = None
    cur_w_near = 0.0
    cur_w_far = 0.0
    fee_pts = cfg.cfe_fee_per_contract_usd / cfg.vx_multiplier

    def _outright_rate(vix_lvl: float, px: float, mult: float) -> float:
        hs = (0.025 if vix_lvl < 20.0 else (0.050 if vix_lvl < 30.0 else 0.100)) * mult
        return ((hs + fee_pts) * cost_stress_mult) / max(px, 5.0)

    def _spread_rate(vix_lvl: float, px: float, mult: float) -> float:
        sp_hs = (0.050 if vix_lvl < 30.0 else 0.100) * mult
        return ((sp_hs + 2.0 * fee_pts) * cost_stress_mult) / max(px, 5.0)

    for i in range(n):
        dt = dates[i]
        vix_t = float(df["VIX"].iloc[i]) if pd.notna(df["VIX"].iloc[i]) else 20.0

        if active_near_exp is not None and active_far_exp is not None:
            r_n = ret_lookup.get((dt, active_near_exp), 0.0)
            r_f = ret_lookup.get((dt, active_far_exp), 0.0)
            r_n = 0.0 if np.isnan(r_n) else r_n
            r_f = 0.0 if np.isnan(r_f) else r_f
            gross_ex_ret[i] = cur_w_near * r_n + cur_w_far * r_f
            held_near_arr[i] = cur_w_near
            held_far_arr[i] = cur_w_far
            near_dte = int((active_near_exp - dt).days)
        else:
            near_dte = -1

        des_near = float(tgt_w_near.iloc[i])
        des_far = float(tgt_w_far.iloc[i])
        if abs(des_near) + abs(des_far) < 1e-8:
            continue

        new_near_exp = df["VX2_expiry"].iloc[i]
        new_far_exp = df["VX5_expiry"].iloc[i] if pd.notna(df["VX5_expiry"].iloc[i]) else df["VX4_expiry"].iloc[i]
        px_near_new = float(df["VX2"].iloc[i])
        px_far_new = float(df["VX5"].iloc[i]) if pd.notna(df["VX5"].iloc[i]) else float(df["VX4"].iloc[i])

        if active_near_exp is None:
            cost_arr[i] += (
                abs(des_near) * _outright_rate(vix_t, px_near_new, 1.0)
                + abs(des_far) * _outright_rate(vix_t, px_far_new, cfg.back_month_spread_mult)
            )
            to_rebal[i] += abs(des_near) + abs(des_far)
            active_near_exp = pd.Timestamp(new_near_exp)
            active_far_exp = pd.Timestamp(new_far_exp)
            cur_w_near, cur_w_far = des_near, des_far

        elif near_dte <= roll_dte_threshold:
            roll_n = min(abs(cur_w_near), abs(des_near))
            roll_f = min(abs(cur_w_far), abs(des_far))
            resize_n = abs(abs(des_near) - abs(cur_w_near))
            resize_f = abs(abs(des_far) - abs(cur_w_far))

            cost_arr[i] += (
                roll_n * _spread_rate(vix_t, px_near_new, 1.0)
                + roll_f * _spread_rate(vix_t, px_far_new, cfg.back_month_spread_mult)
                + resize_n * _outright_rate(vix_t, px_near_new, 1.0)
                + resize_f * _outright_rate(vix_t, px_far_new, cfg.back_month_spread_mult)
            )
            to_roll[i] += 2.0 * (roll_n + roll_f)
            to_rebal[i] += resize_n + resize_f
            active_near_exp = pd.Timestamp(new_near_exp)
            active_far_exp = pd.Timestamp(new_far_exp)
            cur_w_near, cur_w_far = des_near, des_far
            n_monthly_rolls += 1

        else:
            drift_near = abs(des_near - cur_w_near) / max(abs(cur_w_near), 1e-6)
            drift_far = abs(des_far - cur_w_far) / max(abs(cur_w_far), 1e-6)
            if max(drift_near, drift_far) > rebal_band:
                px_n_cur = settle_lookup.get((dt, active_near_exp), px_near_new)
                px_f_cur = settle_lookup.get((dt, active_far_exp), px_far_new)
                dn = abs(des_near - cur_w_near)
                dfar = abs(des_far - cur_w_far)
                cost_arr[i] += (
                    dn * _outright_rate(vix_t, px_n_cur, 1.0)
                    + dfar * _outright_rate(vix_t, px_f_cur, cfg.back_month_spread_mult)
                )
                to_rebal[i] += dn + dfar
                cur_w_near, cur_w_far = des_near, des_far
                n_band_rebals += 1

    gross_total = df["bil_ret"].to_numpy() + gross_ex_ret
    net_total = gross_total - cost_arr
    out = pd.DataFrame(
        {
            "held_w_near": held_near_arr,
            "held_w_far": held_far_arr,
            "gross_total_ret": gross_total,
            "cost_drag": cost_arr,
            "net_total_ret": net_total,
            "net_excess_ret": net_total - df["bil_ret"].to_numpy(),
            "turnover_total": to_roll + to_rebal,
        },
        index=dates,
    )
    out.attrs["n_monthly_rolls"] = n_monthly_rolls
    out.attrs["n_band_rebals"] = n_band_rebals
    return out


# -------------------------------------------------------------------------
# Risk, Drawdown, Variance-Drain & Newey-West HAC CAPM Analytics
# -------------------------------------------------------------------------
def compute_max_drawdown(ret: pd.Series) -> float:
    """
    Compute exact maximum drawdown anchored at initial wealth = 1.0 prior to day 1,
    preventing under-reported drawdowns when a sub-window opens with a negative day.
    """
    r = ret.dropna().to_numpy(dtype=float)
    if len(r) == 0:
        return np.nan
    wealth = np.concatenate(([1.0], np.cumprod(1.0 + r)))
    peaks = np.maximum.accumulate(wealth)
    return float((wealth / peaks - 1.0).min())


def compute_performance_metrics(
    ret: pd.Series,
    bil_ret: pd.Series,
    spy_ret: pd.Series,
    turnover: pd.Series | None = None,
    cost_drag: pd.Series | None = None,
) -> Dict[str, float]:
    """Compute comprehensive annualized risk-adjusted, tail-risk, and cost metrics."""
    r = ret.dropna()
    rf = bil_ret.reindex(r.index).fillna(0.0)
    spy = spy_ret.reindex(r.index).fillna(0.0)
    excess = r - rf

    years = len(r) / TRADING_DAYS_PER_YEAR
    wealth = (1.0 + r).cumprod()
    cagr = float(wealth.iloc[-1] ** (1.0 / years) - 1.0) if wealth.iloc[-1] > 0 else -1.0
    ann_vol = float(r.std() * np.sqrt(TRADING_DAYS_PER_YEAR))

    ex_vol = float(excess.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
    sharpe = float((excess.mean() * TRADING_DAYS_PER_YEAR) / ex_vol) if ex_vol > 0 else np.nan

    downside = excess.clip(upper=0.0)
    down_vol = float(np.sqrt((downside ** 2).mean()) * np.sqrt(TRADING_DAYS_PER_YEAR))
    sortino = float((excess.mean() * TRADING_DAYS_PER_YEAR) / down_vol) if down_vol > 0 else np.nan

    max_dd = compute_max_drawdown(r)
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else np.nan
    q01 = float(r.quantile(0.01))
    cvar_99 = float(r[r <= q01].mean())

    ann_to = float(turnover.reindex(r.index).mean() * TRADING_DAYS_PER_YEAR) if turnover is not None else np.nan
    ann_cost_bps = float(cost_drag.reindex(r.index).mean() * TRADING_DAYS_PER_YEAR * 1e4) if cost_drag is not None else 0.0

    return {
        "CAGR": cagr,
        "Ann. Vol": ann_vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max DD": max_dd,
        "Calmar": calmar,
        "Worst Day": float(r.min()),
        "CVaR 99%": cvar_99,
        "Skew": float(r.skew()),
        "SPY Corr": float(r.corr(spy)),
        "Ann. Turn": ann_to,
        "Cost (bps/yr)": ann_cost_bps,
    }


def variance_drain_stats(ret: pd.Series) -> Dict[str, float]:
    """Decompose arithmetic mean, geometric CAGR, realized drag, and 0.5*sigma^2."""
    r = ret.dropna()
    years = len(r) / TRADING_DAYS_PER_YEAR
    wealth = (1.0 + r).cumprod()
    cagr = float(wealth.iloc[-1] ** (1.0 / years) - 1.0) if wealth.iloc[-1] > 0 else -1.0
    arith_ann = float(r.mean() * TRADING_DAYS_PER_YEAR)
    ann_vol = float(r.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
    return {
        "Arith. Mean": arith_ann,
        "Geometric CAGR": cagr,
        "Realized Drag (Arith - CAGR)": arith_ann - cagr,
        "0.5 * Vol^2 Approx": 0.5 * (ann_vol ** 2),
        "Ann. Vol": ann_vol,
        "Max DD": compute_max_drawdown(r),
    }


def capm_newey_west_hac(
    strat_ret: pd.Series,
    spy_ret: pd.Series,
    bil_ret: pd.Series,
    maxlags: int = 5,
) -> Dict[str, float]:
    """
    Estimate daily excess-return CAPM regression against SPY using Newey-West
    Bartlett-kernel HAC standard errors with finite-sample DOF adjustment.
    """
    df = pd.DataFrame({"y": strat_ret - bil_ret, "x": spy_ret - bil_ret}).dropna()
    y = df["y"].to_numpy(dtype=float)
    x = df["x"].to_numpy(dtype=float)
    n = len(y)
    X = np.column_stack([np.ones(n), x])

    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ (X.T @ y)
    resid = y - X @ b

    u = X * resid[:, None]
    S = u.T @ u
    for lag in range(1, maxlags + 1):
        w = 1.0 - lag / (maxlags + 1.0)
        gamma_l = u[lag:].T @ u[:-lag]
        S += w * (gamma_l + gamma_l.T)

    cov_hac = (n / (n - 2.0)) * (xtx_inv @ S @ xtx_inv)
    se = np.sqrt(np.diag(cov_hac))

    t_alpha = float(b[0] / se[0])
    t_beta = float(b[1] / se[1])
    p_alpha = float(2.0 * student_t.sf(abs(t_alpha), df=n - 2))

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    resid_vol_ann = float(np.std(resid, ddof=2) * np.sqrt(TRADING_DAYS_PER_YEAR))
    ann_alpha = float(b[0] * TRADING_DAYS_PER_YEAR)

    return {
        "Ann. Alpha": ann_alpha,
        "Alpha t (HAC)": t_alpha,
        "Alpha p-val": p_alpha,
        "SPY Beta": float(b[1]),
        "Beta t (HAC)": t_beta,
        "R2": r2,
        "Info Ratio": ann_alpha / resid_vol_ann if resid_vol_ann > 0 else np.nan,
    }
