"""Offline unit & integrity test suite for the VRP & VIX Term-Structure codebase."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure repository root is importable regardless of pytest invocation directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtester import (
    capm_newey_west_hac,
    compute_daily_roll_fraction,
    compute_max_drawdown,
    run_futures_backtest,
)
from src.config import DEFAULT_CONFIG
from src.data_loader import compute_nominal_vx_expiry
from src.options_overlay import black76_option_price, simulate_monetized_vix_call_overlay
from src.signals import build_causal_signal_panel


# -------------------------------------------------------------------------
# 1. Black-76 Option Pricing & Boundary Tests
# -------------------------------------------------------------------------
def test_black76_put_call_parity_and_greeks() -> None:
    F, K, T, r, sigma = 21.5, 30.0, 35.0 / 365.0, 0.045, 1.05
    c_px, c_delta, c_vega = black76_option_price(F, K, T, r, sigma, "call")
    p_px, p_delta, p_vega = black76_option_price(F, K, T, r, sigma, "put")

    disc = np.exp(-r * T)
    assert abs((c_px - p_px) - disc * (F - K)) < 1e-10
    assert abs((c_delta - p_delta) - disc) < 1e-10
    assert abs(c_vega - p_vega) < 1e-10
    assert 0.0 < c_delta < disc
    assert c_vega > 0.0


def test_black76_expiry_intrinsic_and_invalid_type() -> None:
    c_itm, dc_itm, vc_itm = black76_option_price(35.0, 25.0, 0.0, 0.04, 1.0, "call")
    assert c_itm == pytest.approx(10.0)
    assert dc_itm == pytest.approx(1.0)
    assert vc_itm == 0.0

    c_otm, dc_otm, _ = black76_option_price(18.0, 25.0, 0.0, 0.04, 1.0, "call")
    assert c_otm == 0.0 and dc_otm == 0.0

    with pytest.raises(ValueError, match="Invalid option_type"):
        black76_option_price(20.0, 25.0, 0.1, 0.04, 0.9, "straddle")


# -------------------------------------------------------------------------
# 2. Cboe VX Expiration Calendar & Roll Continuity Tests
# -------------------------------------------------------------------------
def test_nominal_vx_expiry_is_always_wednesday() -> None:
    for year in range(2015, 2027):
        for month in range(1, 13):
            exp = compute_nominal_vx_expiry(year, month)
            assert exp.weekday() == 2, f"Expected Wednesday for {year}-{month:02d}, got {exp}"


def test_roll_fraction_avoids_switch_day_spike() -> None:
    dates = pd.bdate_range("2024-01-10", periods=6)
    exp1 = pd.Timestamp("2024-01-17")
    exp2 = pd.Timestamp("2024-02-14")
    df = pd.DataFrame(
        {
            "VX1_expiry": [exp1, exp1, exp1, exp2, exp2, exp2],
            "w1_eod": [0.10, 0.05, 0.00, 0.95, 0.90, 0.85],
        },
        index=dates,
    )
    rf = compute_daily_roll_fraction(df)
    # On roll switch day (index 3), roll fraction must be 0.05 (not 0.95 or 1.00)
    assert rf.iloc[3] == pytest.approx(0.05)
    assert rf.iloc[4] == pytest.approx(0.05)
    assert rf.max() <= 0.05 + 1e-12


# -------------------------------------------------------------------------
# 3. Anchored Drawdown Test (Verifies NB04 Sub-Window Fix)
# -------------------------------------------------------------------------
def test_compute_max_drawdown_anchored_at_one() -> None:
    # Mimics Aug 2024 S2 opening with an immediate loss day
    ret = pd.Series([-0.04, -0.02, 0.01, -0.01])
    dd = compute_max_drawdown(ret)
    expected_trough = (1.0 - 0.04) * (1.0 - 0.02) * (1.0 + 0.01) * (1.0 - 0.01) - 1.0
    expected_day2 = (1.0 - 0.04) * (1.0 - 0.02) - 1.0
    assert dd == pytest.approx(min(expected_trough, expected_day2))
    assert dd < -0.058  # Unanchored cumprod would falsely report ~ -0.02


# -------------------------------------------------------------------------
# 4. Zero-Lookahead Perturbation Test on Signal Engineering
# -------------------------------------------------------------------------
def test_signal_panel_zero_lookahead_perturbation() -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-02", periods=320)
    cut = dates[270]

    close = 4000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(dates))))
    open_px = close * np.exp(rng.normal(0.0, 0.003, len(dates)))
    high = np.maximum(open_px, close) * (1.0 + np.abs(rng.normal(0.004, 0.002, len(dates))))
    low = np.minimum(open_px, close) * (1.0 - np.abs(rng.normal(0.004, 0.002, len(dates))))

    ohlc = pd.DataFrame({"open": open_px, "high": high, "low": low, "close": close}, index=dates)
    vix = 18.0 + np.cumsum(rng.normal(0.0, 0.3, len(dates))).clip(-6.0, 15.0)
    panel = pd.DataFrame(
        {
            "VIX": vix,
            "VIX3M": vix + 2.0,
            "VIX9D": vix - 0.5,
            "VVIX": 95.0 + rng.normal(0.0, 5.0, len(dates)),
            "VX1": vix + 0.8,
            "VX2": vix + 1.9,
            "VX1_dte": np.tile(np.arange(20, 0, -1), len(dates) // 20 + 1)[: len(dates)],
            "VX_CM30_level": vix + 1.3,
            "m1_m2_slope_30d": 0.06 + rng.normal(0.0, 0.01, len(dates)),
            "vix_vix3m_ratio": vix / (vix + 2.0),
            "cm30_excess_ret": rng.normal(-0.001, 0.04, len(dates)),
        },
        index=dates,
    )

    orig = build_causal_signal_panel(panel, ohlc)

    pert_panel = panel.copy()
    float_cols = pert_panel.select_dtypes(include=["floating"]).columns
    pert_panel.loc[pert_panel.index > cut, float_cols] *= 1.75
    pert_ohlc = ohlc.astype(float).copy()
    pert_ohlc.loc[pert_ohlc.index > cut, ["open", "high", "low", "close"]] *= 1.75

    recomputed = build_causal_signal_panel(pert_panel, pert_ohlc)
    pd.testing.assert_frame_equal(orig.loc[:cut], recomputed.loc[:cut], rtol=0.0, atol=0.0)


# -------------------------------------------------------------------------
# 5. Backtester Lag & Transaction-Cost Monotonicity Test
# -------------------------------------------------------------------------
def test_futures_backtest_lag_and_cost_monotonicity() -> None:
    dates = pd.bdate_range("2024-01-02", periods=30)
    df = pd.DataFrame(
        {
            "bil_ret": 0.00015,
            "cm30_excess_ret": np.linspace(-0.01, 0.02, 30),
            "cm120_excess_ret": np.linspace(-0.005, 0.01, 30),
            "VX1_expiry": pd.Timestamp("2024-02-14"),
            "w1_eod": np.linspace(0.95, 0.05, 30),
            "VIX": 18.0,
            "VX_CM30_level": 19.0,
            "VX4": 21.0,
        },
        index=dates,
    )
    w30 = pd.Series(-0.20, index=dates)
    w120 = pd.Series(0.40, index=dates)

    res_0x = run_futures_backtest(df, w30, w120, DEFAULT_CONFIG, exec_lag=1, cost_stress_mult=0.0)
    res_1x = run_futures_backtest(df, w30, w120, DEFAULT_CONFIG, exec_lag=1, cost_stress_mult=1.0)
    res_2x = run_futures_backtest(df, w30, w120, DEFAULT_CONFIG, exec_lag=1, cost_stress_mult=2.0)

    # First day must have zero position under exec_lag=1
    assert res_1x["held_w30"].iloc[0] == 0.0
    assert res_1x["held_w30"].iloc[1] == pytest.approx(-0.20)
    assert (res_0x["cost_drag"] == 0.0).all()
    assert (res_1x["cost_drag"] >= 0.0).all()
    assert (res_2x["cost_drag"] >= res_1x["cost_drag"]).all()
    assert (res_0x["net_total_ret"] >= res_1x["net_total_ret"]).all()
    assert (res_1x["net_total_ret"] >= res_2x["net_total_ret"]).all()

    with pytest.raises(ValueError, match="exec_lag"):
        run_futures_backtest(df, w30, w120, DEFAULT_CONFIG, exec_lag=0)


# -------------------------------------------------------------------------
# 6. Monetized Black-76 Overlay Risk-Control Test
# -------------------------------------------------------------------------
def test_monetized_overlay_triggers_monetization_and_trim() -> None:
    dates = pd.bdate_range("2024-01-02", periods=10)
    exp_a = pd.Timestamp("2024-02-21")
    exp_b = pd.Timestamp("2024-03-20")

    # Day 4 spikes VX2 from 16 -> 42 (forces delta >= 0.50 -> monetization);
    # Day 7 cuts short target from -0.30 -> -0.05 (forces dynamic overhedge trim)
    vx2_prices = [16.0, 16.0, 16.5, 17.0, 42.0, 26.0, 25.0, 25.0, 24.5, 24.0]
    df = pd.DataFrame(
        {
            "bil_ret": 0.00015,
            "VVIX": 100.0,
            "VIX": vx2_prices,
            "VX2": vx2_prices,
            "VX2_expiry": [exp_a] * 5 + [exp_b] * 5,
            "VX2_dte": [40] * 10,
        },
        index=dates,
    )
    settle_lookup = {}
    for dt, px in zip(dates, vx2_prices):
        settle_lookup[(dt, exp_a)] = px
        settle_lookup[(dt, exp_b)] = px

    target_w = pd.Series([-0.30] * 7 + [-0.05] * 3, index=dates)
    ov = simulate_monetized_vix_call_overlay(
        df=df,
        settle_lookup=settle_lookup,
        target_w_cm30=target_w,
        exec_lag=1,
        moneyness=1.80,
        hedge_coverage=1.00,
        delta_monetize=0.50,
        overhedge_trim_mult=1.25,
    )
    assert ov.attrs["n_monetizations"] >= 1
    assert ov.attrs["n_trims"] >= 1
    assert ov["opt_net_pnl"].iloc[4] > 0.10  # Positive convex crisis payoff on spike day


# -------------------------------------------------------------------------
# 7. Newey-West HAC CAPM Recovery Test
# -------------------------------------------------------------------------
def test_capm_newey_west_hac_recovers_known_parameters() -> None:
    rng = np.random.default_rng(7)
    n = 1000
    dates = pd.bdate_range("2020-01-02", periods=n)
    bil = pd.Series(0.0001, index=dates)
    spy_ex = rng.normal(0.0004, 0.01, n)
    spy = pd.Series(spy_ex + 0.0001, index=dates)

    true_alpha_daily = 0.05 / 252.0
    true_beta = 0.40
    noise = rng.normal(0.0, 0.002, n)
    strat = pd.Series(0.0001 + true_alpha_daily + true_beta * spy_ex + noise, index=dates)

    res = capm_newey_west_hac(strat, spy, bil, maxlags=5)
    assert res["SPY Beta"] == pytest.approx(true_beta, abs=0.03)
    assert res["Ann. Alpha"] == pytest.approx(0.05, abs=0.02)
    assert res["Alpha t (HAC)"] > 2.5
    assert res["Beta t (HAC)"] > 20.0
