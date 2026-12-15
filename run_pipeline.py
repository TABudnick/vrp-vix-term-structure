#!/usr/bin/env python3
"""
End-to-End Pipeline Runner: VRP & VIX Term-Structure Research Framework
=======================================================================
Usage:
    python run_pipeline.py              # Run from local cache (fast, reproducible)
    python run_pipeline.py --refresh    # Refresh Cboe & Yahoo feeds before running
    python run_pipeline.py --no-plots   # Skip PNG figure generation
"""

from __future__ import annotations

import argparse
import logging
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")  # Headless backend for clean CLI / CI execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtester import (
    build_strategy_target_weights,
    capm_newey_west_hac,
    compute_max_drawdown,
    compute_performance_metrics,
    run_futures_backtest,
    run_monthly_spreadbook_calendar,
    variance_drain_stats,
)
from src.config import (
    CFE_4PM_ALIGN_DATE,
    CONTRACT_END_YEAR,
    CONTRACT_START_YEAR,
    DEFAULT_CONFIG,
    FIGURES_DIR,
    IS_END_DATE,
    MAX_MATURITY_RANK,
    OOS_START_DATE,
    PROCESSED_DIR,
    RAW_DIR,
    REPORTS_DIR,
    TRADING_DAYS_PER_YEAR,
    ensure_directories,
)
from src.curve_builder import (
    assemble_master_panel,
    build_term_structure_and_cm30,
    clean_and_audit_vx_contracts,
    run_data_integrity_audit,
)
from src.data_loader import (
    fetch_cboe_spot_indices,
    fetch_cboe_vx_futures,
    fetch_spx_ohlc,
    fetch_yfinance_benchmarks,
)
from src.options_overlay import (
    simulate_monetized_vix_call_overlay,
    simulate_rolling_otm_vix_call_overlay,
)
from src.signals import (
    attach_curve_sleeves_and_hedge_ratio,
    build_causal_signal_panel,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("vrp_pipeline")

plt.style.use("seaborn-v0_8-whitegrid")


def generate_figures(
    panel: pd.DataFrame,
    common_start: pd.Timestamp,
    returns_map: Dict[str, pd.Series],
    s3c_gross_ret: pd.Series,
) -> None:
    """Save three publication-ready PNG figures to reports/figures/ for README.md."""
    # ------------------------------------------------------------------
    # Figure 1: Synthetic CM30 vs. VIXY Validation & Curve Snapshots
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    valid_etp = panel[["cm30_excess_ret", "VIXY"]].dropna().copy()
    cm30_norm = 100.0 * (1.0 + valid_etp["cm30_excess_ret"]).cumprod()
    vixy_norm = 100.0 * (valid_etp["VIXY"] / valid_etp["VIXY"].iloc[0])

    axes[0].semilogy(cm30_norm.index, cm30_norm, label="Synthetic VX CM30 (0 bps fee)", lw=1.7, color="#1f77b4")
    axes[0].semilogy(vixy_norm.index, vixy_norm, label="VIXY ETF (Live Product)", lw=1.4, ls="--", color="#ff7f0e")
    axes[0].axvline(CFE_4PM_ALIGN_DATE, color="black", lw=1.0, ls=":")
    axes[0].text(
        CFE_4PM_ALIGN_DATE + pd.Timedelta(days=45),
        cm30_norm.min() * 1.4,
        "CFE 4:00 PM Align\n(r = 0.9976)",
        fontsize=8.5,
        fontweight="bold",
    )
    axes[0].set_title("Constant-Maturity VX Futures Engine vs. VIXY (Log)", fontweight="bold")
    axes[0].set_ylabel("Wealth Index (Base = 100)")
    axes[0].legend(loc="upper right", fontsize=8.5)

    snapshot_dates = {
        "Calm Contango (2017-11-03)": "2017-11-03",
        "Volmageddon (2018-02-05)": "2018-02-05",
        "COVID Peak (2020-03-16)": "2020-03-16",
        f"Latest ({panel.index.max().strftime('%Y-%m-%d')})": panel.index.max().strftime("%Y-%m-%d"),
    }
    vx_cols = [f"VX{i}" for i in range(1, MAX_MATURITY_RANK + 1)]
    dte_cols = [f"VX{i}_dte" for i in range(1, MAX_MATURITY_RANK + 1)]
    for label, dt_str in snapshot_dates.items():
        dt = pd.Timestamp(dt_str)
        if dt in panel.index:
            row = panel.loc[dt]
            axes[1].plot(
                [0.0] + [row[c] for c in dte_cols],
                [row["VIX"]] + [row[c] for c in vx_cols],
                marker="o",
                lw=1.8,
                label=label,
            )
    axes[1].set_title("Spot VIX & VX1–VX6 Futures Curve Across Regimes", fontweight="bold")
    axes[1].set_xlabel("Calendar Days to Expiration (DTE)")
    axes[1].set_ylabel("Volatility Points")
    axes[1].legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "01_curve_and_etp_validation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Cumulative Net Wealth & Underwater Drawdowns (IS + OOS)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.8), sharex=True)
    plot_specs = [
        ("S1_Baseline_Short_CM30", "S1: Unhedged Short CM30", "#7f7f7f", "-"),
        ("S2_Regime_Short_CM30", "S2: Regime-Filtered Short CM30", "#1f77b4", "-"),
        ("S3C_Calendar_SpreadBook", "S3C: Monthly Spread-Book Calendar", "#2ca02c", "-"),
        ("S4v2_Monetized_1.85x_100%", "S4v2: Monetized Black-76 Tail-Hedge", "#d62728", "-"),
    ]

    for key, lbl, col, ls in plot_specs:
        r = returns_map[key].loc[common_start:]
        w = (1.0 + r).cumprod()
        dd = (w / w.cummax() - 1.0) * 100.0
        axes[0].semilogy(w.index, w, label=lbl, color=col, lw=1.7, ls=ls)
        axes[1].plot(dd.index, dd, label=lbl, color=col, lw=1.4, ls=ls)

    spy_w = (1.0 + panel.loc[common_start:, "spy_ret"]).cumprod()
    axes[0].semilogy(spy_w.index, spy_w, label="SPY Benchmark", color="black", lw=1.1, ls="--", alpha=0.7)

    for ax in axes:
        ax.axvline(OOS_START_DATE, color="black", lw=1.1, ls=":")
    axes[0].text(OOS_START_DATE + pd.Timedelta(days=35), 0.55, "OOS Holdout (2022+) ->", fontsize=9, fontweight="bold")
    axes[0].set_title("Vol-Targeted (10% Vol) VRP & Curve Strategies — Net of Modeled CFE Costs", fontweight="bold")
    axes[0].set_ylabel("Growth of $1 (Log Scale)")
    axes[0].legend(loc="upper left", fontsize=8.5, ncol=2)

    axes[1].set_title("Underwater Drawdown Comparison", fontweight="bold")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].legend(loc="lower left", fontsize=8.5, ncol=2)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "02_strategy_wealth_and_drawdowns.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Volmageddon Monetization Fix & Calendar Execution Audit
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    vm_sl = slice("2018-01-26", "2018-02-28")
    for key, lbl, col, ls in [
        ("S1_Baseline_Short_CM30", "S1: Unhedged Short CM30", "#7f7f7f", "-"),
        ("S4_TailHedged_Static", "S4: Static Call (1.45x / 100%)", "#d62728", "--"),
        ("S4v2_Monetized_1.85x_100%", "S4v2: Monetized (1.85x / Delta>=0.50)", "#1f77b4", "-"),
    ]:
        cum = ((1.0 + returns_map[key].loc[vm_sl]).cumprod() - 1.0) * 100.0
        axes[0].plot(cum.index, cum, label=lbl, color=col, lw=1.9, ls=ls)
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_title("Volmageddon Replay: Eliminating the Feb 6 Over-Hedge Snapback", fontweight="bold")
    axes[0].set_ylabel("Cumulative Return (%)")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(loc="lower left", fontsize=8.5)

    for ser, lbl, col, ls in [
        (s3c_gross_ret.loc[common_start:], "S3C Monthly Spread-Book (0x Gross)", "#2ca02c", "--"),
        (returns_map["S3C_Calendar_SpreadBook"].loc[common_start:], "S3C Monthly Spread-Book (1x Spread)", "#1f77b4", "-"),
        (returns_map["S3A_RV_Calendar_Unfiltered"].loc[common_start:], "S3A Daily 5% Outright Roll (1x CFE)", "#d62728", "-"),
    ]:
        w = (1.0 + ser).cumprod()
        axes[1].semilogy(w.index, w, label=lbl, color=col, lw=1.6, ls=ls)
    axes[1].axvline(OOS_START_DATE, color="black", lw=1.1, ls=":")
    axes[1].set_title("Calendar Spread Execution Audit: Roll Friction vs. Gross Carry", fontweight="bold")
    axes[1].set_ylabel("Growth of $1 (Log Scale)")
    axes[1].legend(loc="lower left", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "03_volmageddon_monetization_and_spreadbook.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved 3 publication-ready figures to %s", FIGURES_DIR)


def run_pipeline(refresh: bool = False, save_plots: bool = True) -> None:
    ensure_directories()

    # 1. Ingestion & Curve Construction
    logger.info("Step 1/5: Loading Cboe spot indices, monthly VX futures, and benchmarks...")
    spot_vol_df = fetch_cboe_spot_indices(force_refresh=refresh)
    raw_vx_df, manifest_df = fetch_cboe_vx_futures(
        start_year=CONTRACT_START_YEAR,
        end_year=CONTRACT_END_YEAR,
        refresh_active=refresh,
    )
    benchmarks_df = fetch_yfinance_benchmarks(
        cache_path=RAW_DIR / "benchmarks.parquet",
        force_refresh=refresh,
    )
    spx_ohlc = fetch_spx_ohlc(cache_path=RAW_DIR / "spx_ohlc.parquet", force_refresh=refresh)

    tradable_vx_df, soq_audit_df, vx_stats = clean_and_audit_vx_contracts(raw_vx_df)
    vx_curve_df = build_term_structure_and_cm30(tradable_vx_df, max_rank=MAX_MATURITY_RANK)
    master_panel = assemble_master_panel(vx_curve_df, spot_vol_df, benchmarks_df)
    audit_metrics = run_data_integrity_audit(master_panel)

    logger.info(
        "Step 1 Audit Passed | Post-4PM VIXY corr=%.4f | Weekly corr=%.4f | Tradable rows=%s",
        audit_metrics["post_4pm_daily_corr_vixy"],
        audit_metrics["weekly_corr_vixy"],
        f"{vx_stats['clean_tradable_rows']:,}",
    )

    # 2. Causal Signal Engineering & Curve Sleeves
    logger.info("Step 2/5: Engineering causal VRP & term-structure signals...")
    signal_panel = build_causal_signal_panel(master_panel, spx_ohlc)
    panel = attach_curve_sleeves_and_hedge_ratio(signal_panel, tradable_vx_df)

    # Persist clean Parquet artifacts
    master_panel.to_parquet(PROCESSED_DIR / "vix_term_structure_master.parquet")
    tradable_vx_df.to_parquet(PROCESSED_DIR / "vx_contracts_clean.parquet", index=False)
    soq_audit_df.to_parquet(PROCESSED_DIR / "vx_soq_audit.parquet", index=False)
    panel.to_parquet(PROCESSED_DIR / "vrp_signals_panel.parquet")

    common_start = panel[["hedge_ratio_cm30_cm120", "vvix_pct_252d", "cm30_rvol_63d"]].dropna().index.min()
    ret_lookup = tradable_vx_df.set_index(["trade_date", "expiry"])["ret_1d"].to_dict()
    settle_lookup = tradable_vx_df.set_index(["trade_date", "expiry"])["settle"].to_dict()

    # 3. Core Futures Backtests + Spread-Book Calendar + Black-76 Option Overlays
    logger.info("Step 3/5: Running futures, spread-book calendar, and Black-76 option backtests...")
    weights = build_strategy_target_weights(panel, DEFAULT_CONFIG)
    bt_map = {
        name: run_futures_backtest(panel, w30, w120, DEFAULT_CONFIG, exec_lag=1, cost_stress_mult=1.0)
        for name, (w30, w120) in weights.items()
    }

    s3c_gross = run_monthly_spreadbook_calendar(panel, ret_lookup, settle_lookup, DEFAULT_CONFIG, cost_stress_mult=0.0)
    s3c_net = run_monthly_spreadbook_calendar(panel, ret_lookup, settle_lookup, DEFAULT_CONFIG, cost_stress_mult=1.0)

    w30_s1, _ = weights["S1_Baseline_Short_CM30"]
    ov_static = simulate_rolling_otm_vix_call_overlay(
        panel, settle_lookup, w30_s1, exec_lag=1, moneyness=1.45, hedge_coverage=1.00
    )
    ov_monetized = simulate_monetized_vix_call_overlay(
        panel, settle_lookup, w30_s1, exec_lag=1, moneyness=1.85, hedge_coverage=1.00, delta_monetize=0.50
    )

    s1_bt = bt_map["S1_Baseline_Short_CM30"]
    s4_static_ret = s1_bt["net_total_ret"] + ov_static["opt_net_pnl"]
    s4_static_cost = s1_bt["cost_drag"] + ov_static["opt_cost"]
    s4v2_ret = s1_bt["net_total_ret"] + ov_monetized["opt_net_pnl"]
    s4v2_cost = s1_bt["cost_drag"] + ov_monetized["opt_cost"]

    returns_map: Dict[str, pd.Series] = {
        "S1_Baseline_Short_CM30": s1_bt["net_total_ret"],
        "S2_Regime_Short_CM30": bt_map["S2_Regime_Short_CM30"]["net_total_ret"],
        "S3A_RV_Calendar_Unfiltered": bt_map["S3A_RV_Calendar_Unfiltered"]["net_total_ret"],
        "S3B_RV_Calendar_Regime": bt_map["S3B_RV_Calendar_Regime"]["net_total_ret"],
        "S3C_Calendar_SpreadBook": s3c_net["net_total_ret"],
        "S4_TailHedged_Static": s4_static_ret,
        "S4v2_Monetized_1.85x_100%": s4v2_ret,
        "Benchmark_SPY": panel["spy_ret"],
        "Benchmark_SVXY": panel["svxy_ret"],
    }
    costs_map: Dict[str, pd.Series | None] = {
        "S1_Baseline_Short_CM30": s1_bt["cost_drag"],
        "S2_Regime_Short_CM30": bt_map["S2_Regime_Short_CM30"]["cost_drag"],
        "S3A_RV_Calendar_Unfiltered": bt_map["S3A_RV_Calendar_Unfiltered"]["cost_drag"],
        "S3B_RV_Calendar_Regime": bt_map["S3B_RV_Calendar_Regime"]["cost_drag"],
        "S3C_Calendar_SpreadBook": s3c_net["cost_drag"],
        "S4_TailHedged_Static": s4_static_cost,
        "S4v2_Monetized_1.85x_100%": s4v2_cost,
        "Benchmark_SPY": None,
        "Benchmark_SVXY": None,
    }
    turnover_map: Dict[str, pd.Series | None] = {
        "S1_Baseline_Short_CM30": s1_bt["turnover_total"],
        "S2_Regime_Short_CM30": bt_map["S2_Regime_Short_CM30"]["turnover_total"],
        "S3A_RV_Calendar_Unfiltered": bt_map["S3A_RV_Calendar_Unfiltered"]["turnover_total"],
        "S3B_RV_Calendar_Regime": bt_map["S3B_RV_Calendar_Regime"]["turnover_total"],
        "S3C_Calendar_SpreadBook": s3c_net["turnover_total"],
        "S4_TailHedged_Static": s1_bt["turnover_total"],
        "S4v2_Monetized_1.85x_100%": s1_bt["turnover_total"],
        "Benchmark_SPY": None,
        "Benchmark_SVXY": None,
    }

    # 4. Generate Summary Reports (IS/OOS, Crisis Replay, CAPM HAC, ETP Tracking)
    logger.info("Step 4/5: Computing IS/OOS performance, crisis replay, HAC CAPM, and ETP tables...")
    splits = [
        ("IS (2013-2021)", slice(common_start, IS_END_DATE)),
        ("OOS (2022-Latest)", slice(OOS_START_DATE, panel.index.max())),
    ]

    perf_rows: List[Dict] = []
    capm_rows: List[Dict] = []
    for split_lbl, sl in splits:
        for name, ser in returns_map.items():
            m = compute_performance_metrics(
                ser.loc[sl],
                panel.loc[sl, "bil_ret"],
                panel.loc[sl, "spy_ret"],
                turnover=turnover_map[name].loc[sl] if turnover_map[name] is not None else None,
                cost_drag=costs_map[name].loc[sl] if costs_map[name] is not None else None,
            )
            perf_rows.append({"Split": split_lbl, "Strategy": name, **m})

            if name != "Benchmark_SPY":
                hac = capm_newey_west_hac(
                    ser.loc[sl], panel.loc[sl, "spy_ret"], panel.loc[sl, "bil_ret"], maxlags=5
                )
                capm_rows.append({"Split": split_lbl, "Strategy": name, **hac})

    perf_df = pd.DataFrame(perf_rows).set_index(["Split", "Strategy"])
    capm_df = pd.DataFrame(capm_rows).set_index(["Split", "Strategy"])

    # Crisis Replay (anchored drawdowns)
    crisis_windows = {
        "Volmageddon (Feb 2018) [IS]": ("2018-01-26", "2018-02-28"),
        "COVID-19 Crash (Feb-Apr 2020) [IS]": ("2020-02-14", "2020-04-30"),
        "2022 Rate Bear (Jan-Oct 2022) [OOS]": ("2022-01-03", "2022-10-14"),
        "Aug 2024 Yen-Carry Spike [OOS]": ("2024-07-24", "2024-08-30"),
    }
    crisis_rows: List[Dict] = []
    for event_lbl, (s_dt, e_dt) in crisis_windows.items():
        vix_peak = float(panel.loc[s_dt:e_dt, "VIX"].max())
        for name in (
            "Benchmark_SPY",
            "Benchmark_SVXY",
            "S1_Baseline_Short_CM30",
            "S2_Regime_Short_CM30",
            "S3C_Calendar_SpreadBook",
            "S4_TailHedged_Static",
            "S4v2_Monetized_1.85x_100%",
        ):
            r = returns_map[name].loc[s_dt:e_dt].dropna()
            crisis_rows.append(
                {
                    "Event": event_lbl,
                    "Peak VIX": vix_peak,
                    "Strategy": name,
                    "Cum. Return": float((1.0 + r).prod() - 1.0),
                    "Anchored Max DD": compute_max_drawdown(r),
                    "Worst Day": float(r.min()),
                }
            )
    crisis_df = pd.DataFrame(crisis_rows).set_index(["Event", "Strategy"])

    # Post-4PM Variance-Drain Audit
    syn_long_1x = panel["bil_ret"] + 1.0 * panel["cm30_excess_ret"].fillna(0.0)
    syn_short_05x = panel["bil_ret"] - 0.5 * panel["cm30_excess_ret"].fillna(0.0)
    vd_df = pd.DataFrame(
        {
            "VIXY (+1.0x ETP)": variance_drain_stats(panel.loc[CFE_4PM_ALIGN_DATE:, "vixy_ret"]),
            "Synthetic +1.0x CM30 + BIL": variance_drain_stats(syn_long_1x.loc[CFE_4PM_ALIGN_DATE:]),
            "SVXY (-0.5x ETP)": variance_drain_stats(panel.loc[CFE_4PM_ALIGN_DATE:, "svxy_ret"]),
            "Synthetic -0.5x CM30 + BIL": variance_drain_stats(syn_short_05x.loc[CFE_4PM_ALIGN_DATE:]),
            "S1 Vol-Targeted Short CM30": variance_drain_stats(s1_bt.loc[CFE_4PM_ALIGN_DATE:, "net_total_ret"]),
        }
    ).T

    # Save CSV reports
    perf_df.to_csv(REPORTS_DIR / "is_oos_performance.csv")
    capm_df.to_csv(REPORTS_DIR / "capm_hac_regressions.csv")
    crisis_df.to_csv(REPORTS_DIR / "crisis_replay.csv")
    vd_df.to_csv(REPORTS_DIR / "variance_drain_post4pm.csv")

    # 5. Figures
    if save_plots:
        logger.info("Step 5/5: Generating publication figures...")
        generate_figures(panel, common_start, returns_map, s3c_gross["net_total_ret"])
    else:
        logger.info("Step 5/5: Skipped figure generation (--no-plots).")

    # Concise terminal summary
    cols_show = ["CAGR", "Ann. Vol", "Sharpe", "Max DD", "Calmar", "Worst Day", "Cost (bps/yr)"]
    print("\n" + "=" * 95)
    print(f"VRP & VIX TERM-STRUCTURE PIPELINE COMPLETE ({common_start.date()} -> {panel.index.max().date()})")
    print("=" * 95)
    print(perf_df[cols_show].to_string(float_format=lambda x: f"{x:+.3f}" if abs(x) < 10 else f"{x:.1f}"))
    print("\nSaved reports to:", REPORTS_DIR)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the VRP & VIX Term-Structure research pipeline.")
    parser.add_argument("--refresh", action="store_true", help="Re-download Cboe & Yahoo data instead of using cache.")
    parser.add_argument("--no-plots", action="store_true", help="Skip saving PNG figures to reports/figures/.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(refresh=args.refresh, save_plots=not args.no_plots)
