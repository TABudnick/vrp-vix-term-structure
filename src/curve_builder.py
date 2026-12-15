"""Contract-level VX cleaning, SOQ isolation, term-structure stitching, and roll returns."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import CFE_4PM_ALIGN_DATE, MAX_MATURITY_RANK, START_DATE, TRADING_DAYS_PER_YEAR


def clean_and_audit_vx_contracts(
    raw_df: pd.DataFrame,
    start_date: str = START_DATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """
    Clean raw Cboe VX contract rows, isolate expiration-morning SOQ rows (DTE == 0),
    and compute contract-specific daily returns prior to maturity ranking.
    """
    df = raw_df.copy()
    audit_stats: Dict[str, int] = {"raw_rows": len(df)}

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["trade_date", "expiry"], keep="last")
    audit_stats["duplicates_removed"] = before_dedup - len(df)

    zero_settle_mask = df["settle"].isna() | (df["settle"] <= 0)
    audit_stats["non_positive_settle_dropped"] = int(zero_settle_mask.sum())
    df = df.loc[~zero_settle_mask].copy()

    df["dte"] = (df["expiry"] - df["trade_date"]).dt.days
    post_expiry_mask = df["dte"] < 0
    audit_stats["post_expiry_dropped"] = int(post_expiry_mask.sum())
    df = df.loc[~post_expiry_mask].copy()

    df = df.sort_values(["expiry", "trade_date"]).reset_index(drop=True)
    df["prev_settle"] = df.groupby("expiry")["settle"].shift(1)
    df["diff_1d"] = df["settle"] - df["prev_settle"]
    df["ret_1d"] = df["settle"] / df["prev_settle"] - 1.0

    soq_audit_df = (
        df.loc[df["dte"] == 0, ["expiry", "trade_date", "contract_code", "prev_settle", "settle", "diff_1d", "ret_1d"]]
        .rename(columns={"prev_settle": "last_tue_settle", "settle": "soq_settle", "diff_1d": "soq_jump_pts"})
        .sort_values("expiry")
        .reset_index(drop=True)
    )
    audit_stats["soq_settlement_rows_isolated"] = len(soq_audit_df)

    tradable_df = (
        df.loc[(df["dte"] > 0) & (df["trade_date"] >= pd.Timestamp(start_date))]
        .copy()
        .reset_index(drop=True)
    )
    audit_stats["clean_tradable_rows"] = len(tradable_df)
    return tradable_df, soq_audit_df, audit_stats


def build_rolled_sleeve_returns(
    panel: pd.DataFrame,
    tradable_df: pd.DataFrame,
    near_rank: int,
    far_rank: int,
) -> pd.Series:
    """
    Compute contract-matched constant-maturity excess returns rolling linearly
    from VX_{near_rank} into VX_{far_rank} on the front-month expiration schedule.
    """
    ret_lookup = tradable_df.set_index(["trade_date", "expiry"])["ret_1d"].sort_index()

    held_near_exp = panel[f"VX{near_rank}_expiry"].shift(1)
    held_far_exp = panel[f"VX{far_rank}_expiry"].shift(1)
    held_w_near = panel["w1_eod"].shift(1)
    held_w_far = panel["w2_eod"].shift(1)

    idx_near = pd.MultiIndex.from_arrays([panel.index, held_near_exp])
    idx_far = pd.MultiIndex.from_arrays([panel.index, held_far_exp])

    r_near = pd.Series(ret_lookup.reindex(idx_near).to_numpy(), index=panel.index)
    r_far = pd.Series(ret_lookup.reindex(idx_far).to_numpy(), index=panel.index)

    bad_near = r_near.isna() & (held_w_near.fillna(0.0) > 1e-12)
    bad_far = r_far.isna() & (held_w_far.fillna(0.0) > 1e-12)
    if bad_near.any() or bad_far.any():
        raise RuntimeError(
            f"Missing contract returns on non-zero weights for VX{near_rank}->VX{far_rank}: "
            f"near={int(bad_near.sum())}, far={int(bad_far.sum())}"
        )

    return held_w_near * r_near.fillna(0.0) + held_w_far * r_far.fillna(0.0)


def build_term_structure_and_cm30(
    tradable_df: pd.DataFrame,
    max_rank: int = MAX_MATURITY_RANK,
) -> pd.DataFrame:
    """
    Pivot clean EOD VIX futures into a maturity-ranked matrix (VX1..VXn) and
    construct an SPVXSTR-style 30-day constant-maturity excess return series.
    """
    df = tradable_df.sort_values(["trade_date", "dte"]).copy()
    df["rank"] = df.groupby("trade_date").cumcount() + 1
    df = df.loc[df["rank"] <= max_rank].copy()

    price_wide = df.pivot(index="trade_date", columns="rank", values="settle")
    dte_wide = df.pivot(index="trade_date", columns="rank", values="dte")
    expiry_wide = df.pivot(index="trade_date", columns="rank", values="expiry")
    vol_wide = df.pivot(index="trade_date", columns="rank", values="volume")
    oi_wide = df.pivot(index="trade_date", columns="rank", values="open_interest")

    price_wide.columns = [f"VX{i}" for i in price_wide.columns]
    dte_wide.columns = [f"VX{i}_dte" for i in dte_wide.columns]
    expiry_wide.columns = [f"VX{i}_expiry" for i in expiry_wide.columns]
    vol_wide.columns = [f"VX{i}_vol" for i in vol_wide.columns]
    oi_wide.columns = [f"VX{i}_oi" for i in oi_wide.columns]

    curve = pd.concat([price_wide, dte_wide, expiry_wide, vol_wide, oi_wide], axis=1).sort_index()

    # Compute EOD linear roll weights per VX1 expiration cycle
    max_obs_date = curve.index.max()
    w1_series = pd.Series(index=curve.index, dtype=float)
    unique_expiries = sorted(curve["VX1_expiry"].dropna().unique())
    prev_expiry_map = {
        exp: (unique_expiries[i - 1] if i > 0 else exp - pd.Timedelta(days=28))
        for i, exp in enumerate(unique_expiries)
    }

    for exp, grp in curve.groupby("VX1_expiry"):
        n_obs = len(grp)
        if exp <= max_obs_date:
            rem_days = (n_obs - 1) - np.arange(n_obs)
            w1_vals = rem_days / float(n_obs)
        else:
            prev_exp = prev_expiry_map[exp]
            total_bdays = max(int(np.busday_count(prev_exp.date(), exp.date())), 1)
            rem_bdays = np.array(
                [max(int(np.busday_count(d.date(), exp.date())) - 1, 0) for d in grp.index]
            )
            w1_vals = np.clip(rem_bdays / float(total_bdays), 0.0, 1.0)
        w1_series.loc[grp.index] = w1_vals

    curve["w1_eod"] = w1_series
    curve["w2_eod"] = 1.0 - curve["w1_eod"]
    curve["VX_CM30_level"] = curve["w1_eod"] * curve["VX1"] + curve["w2_eod"] * curve["VX2"]

    # Contract-matched CM30 excess return & wealth index
    curve["cm30_excess_ret"] = build_rolled_sleeve_returns(curve, tradable_df, 1, 2)
    curve["cm30_excess_index"] = 100.0 * (1.0 + curve["cm30_excess_ret"].fillna(0.0)).cumprod()

    # Baseline term-structure spreads
    curve["m1_m2_spread_pts"] = curve["VX2"] - curve["VX1"]
    curve["m1_m2_slope_pct"] = (curve["VX2"] / curve["VX1"]) - 1.0
    dte_diff_12 = (curve["VX2_dte"] - curve["VX1_dte"]).replace(0, np.nan)
    curve["m1_m2_slope_30d"] = curve["m1_m2_slope_pct"] * (30.0 / dte_diff_12)
    if "VX4" in curve.columns:
        curve["m2_m4_slope_pct"] = (curve["VX4"] / curve["VX2"]) - 1.0

    return curve


def assemble_master_panel(
    vx_curve_df: pd.DataFrame,
    spot_vol_df: pd.DataFrame,
    benchmarks_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join spot volatility indices and benchmarks onto the VIX futures trading calendar."""
    panel = vx_curve_df.join(spot_vol_df, how="left").join(benchmarks_df, how="left")
    panel["vix_vix3m_ratio"] = panel["VIX"] / panel["VIX3M"]
    panel["vix9d_vix_ratio"] = panel["VIX9D"] / panel["VIX"]
    panel["vx1_spot_basis_pts"] = panel["VX1"] - panel["VIX"]
    panel["vx1_daily_roll_pts"] = panel["vx1_spot_basis_pts"] / panel["VX1_dte"]

    for col, ret_col in (("BIL", "bil_ret"), ("SPY", "spy_ret"), ("SVXY", "svxy_ret"), ("VIXY", "vixy_ret")):
        if col in panel.columns:
            panel[ret_col] = panel[col].pct_change(fill_method=None).fillna(0.0)
    return panel


def run_data_integrity_audit(panel: pd.DataFrame) -> Dict[str, float]:
    """Run programmatic invariants on the assembled term-structure master panel."""
    assert panel.index.is_monotonic_increasing, "Trade date index is not sorted."
    assert not panel.index.has_duplicates, "Duplicate trade dates found."

    for col in ("VX1", "VX2", "VX3", "VX4"):
        assert (panel[col].dropna() > 0).all(), f"Non-positive values found in {col}."
    assert (panel["VX1_dte"] > 0).all(), "Found DTE <= 0 in tradable VX1 series."
    assert (panel["VX2_dte"] > panel["VX1_dte"]).all(), "VX2_dte <= VX1_dte violation."
    assert (panel["VX3_dte"] > panel["VX2_dte"]).all(), "VX3_dte <= VX2_dte violation."

    assert ((panel["w1_eod"] >= 0.0) & (panel["w1_eod"] <= 1.0)).all(), "w1_eod out of [0, 1]."
    roll_switches = panel["VX1_expiry"] != panel["VX1_expiry"].shift(1)
    prior_w1_on_switch = panel["w1_eod"].shift(1)[roll_switches].iloc[1:]
    assert (prior_w1_on_switch.abs() < 1e-12).all(), "Non-zero w1_eod prior to roll switch."

    comp = pd.DataFrame(
        {
            "cm30": panel["cm30_excess_ret"],
            "vixy": panel["VIXY"].pct_change(fill_method=None),
        }
    ).dropna()

    full_corr = float(comp["cm30"].corr(comp["vixy"]))
    post_corr = float(comp.loc[CFE_4PM_ALIGN_DATE:, "cm30"].corr(comp.loc[CFE_4PM_ALIGN_DATE:, "vixy"]))
    weekly_corr = float(
        ((1.0 + comp["cm30"]).resample("W-FRI").prod() - 1.0).corr(
            (1.0 + comp["vixy"]).resample("W-FRI").prod() - 1.0
        )
    )
    ann_tracking_diff = float((comp["vixy"].mean() - comp["cm30"].mean()) * TRADING_DAYS_PER_YEAR)

    assert post_corr > 0.985, f"Low post-Oct-2020 daily correlation with VIXY: {post_corr:.4f}"
    assert weekly_corr > 0.985, f"Low full-sample weekly correlation with VIXY: {weekly_corr:.4f}"

    return {
        "n_roll_transitions": float(len(prior_w1_on_switch)),
        "full_daily_corr_vixy": full_corr,
        "post_4pm_daily_corr_vixy": post_corr,
        "weekly_corr_vixy": weekly_corr,
        "ann_vixy_minus_cm30": ann_tracking_diff,
        "pct_contango_fut": float((panel["m1_m2_slope_pct"] > 0).mean()),
        "pct_contango_spot": float((panel["vix_vix3m_ratio"] < 1.0).mean()),
    }
