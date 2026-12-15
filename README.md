# Volatility Risk Premium (VRP) & VIX Term-Structure Research Framework

An institutional-grade derivatives research and backtesting framework built directly on **Cboe VIX Futures (`VX1`–`VX6` contracts)**, Cboe spot volatility indices (`VIX9D`, `VIX`, `VIX3M`, `VIX6M`, `VVIX`), and a **Black-76 European VIX call tail-hedge module**.

Rather than relying on retail VIX ETP wrappers—which suffer from leverage resets (`SVXY` cutting from `-1x` to `-0.5x` in February 2018), product terminations (`XIV`), and daily variance drain—this codebase stitches raw monthly Cboe futures contracts from scratch, isolates expiration-morning Special Opening Quotation (`SOQ`) rows, and audits four systematic volatility structures across a strict **In-Sample (`2013–2021`)** and untouched **Out-of-Sample (`2022–2026`)** split.

---

## Executive Findings

1. **Closing-Auction Microstructure Matters (`0.9132` $\rightarrow$ `0.9976`):** Reconstructing a contract-matched `SPVXSTR`-style 30-day constant-maturity futures index (`CM30`) reveals a major structural break on **October 26, 2020**, when CFE shifted `VX` daily settlement from 4:15 PM ET to 4:00 PM ET to match equity/ETF closes. Daily return correlation with `VIXY` jumped from `0.9132` pre-alignment to **`0.9976`** post-alignment (`n = 1,537` days; full-sample weekly correlation `0.9949`). On February 5, 2018 ("Volmageddon"), `CM30` surged `+95.9%` into the 4:15 PM settlement while `VIXY` closed at 4:00 PM up only `+34.2%`, isolating the forced ETP rebalancing dislocation.
2. **Monetized Black-76 Tail Hedging Beats Static Option Overlays Out-of-Sample:** A naive rolling monthly OTM call hedge (`S4`: `1.45x` moneyness, `100%` coverage, static sizing) suffered a `-25.5%` single-day snapback on February 6, 2018 because the portfolio flipped net long volatility after `S1` de-levered. Upgrading to **active delta monetization ($\Delta \ge 0.50$) and dynamic de-leveraging trims (`S4v2`: `1.85x / 100%`, selected strictly In-Sample by Calmar)** cut Volmageddon's worst day from `-16.1%` (`S1`) to `-4.4%` IS, and on the untouched **OOS (`2022–2026`) holdout** lowered Max Drawdown from `-15.1%` to **`-11.6%`**, trimmed 99% CVaR from `-2.9%` to **`-2.4%`**, and nudged OOS Calmar to **`+0.47`** (vs. `+0.44` for `S1` and `+0.41` for `SPY`).
3. **Roll-Volume Conservation Makes Spread-Crossing Calendar Carry Uneconomic:** Front-month `CM30` decays ~4.1x faster than mid-curve `CM120` (`-35.8%/yr` vs. `-8.7%/yr` IS) with only ~2.2x the beta (`1.00` vs. `0.45`), yielding low-beta gross carry (`+0.30` Gross Sharpe IS, `+0.17` Gross Sharpe OOS under monthly spread-book rolling). However, rolling `~1.3x` gross notional across two legs 12 times per year generates `29x–34x` annual turnover regardless of whether rolls happen 5%/day (`S3A`: `743–843 bps/yr` modeled cost) or discretely via monthly CFE spread books (`S3C`: `582–629 bps/yr`). At institutional sizing, front-to-back VIX calendar carry is primarily a passive liquidity-provider trade rather than a spread-crossing taker strategy.
4. **Honest CAPM Verdict (Newey-West HAC):** Net of modeled CFE fees and regime-dependent tick slippage, **no sleeve generated statistically significant positive CAPM alpha** against `SPY` in either IS or OOS (`S1` OOS alpha `+0.1%`, HAC $t = +0.02$; `S4v2` OOS alpha `-0.8%`, HAC $t = -0.32$). Systematic short-volatility sleeves predominantly re-express equity market beta (`+0.34` to `+0.42`, HAC $t = +7.0$ to `+13.2`, $R^2 = 0.37\text{--}0.52$) with modifiable left-tail convexity.

---

## Core Empirical Results (Net of Modeled CFE Friction)

All strategies target **10% annualized volatility** using a conservative causal estimator (`max(21d_vol, 63d_vol)` with volatility floors and notional caps), earn `BIL` T-bill collateral yield on margin cash, and incur modeled CFE exchange/clearing fees (`$2.00`/contract) plus VIX-regime-dependent half-spread slippage (`0.5 / 1.0 / 2.0` ticks across `VIX < 20 / 20–30 / >= 30`, scaled `1.5x` on back-month legs; options modeled with `1.15 * VVIX` vol-of-vol and `5%` half-spreads floored at `$0.05`).

### Out-of-Sample Holdout (`2022-01-01` to `2026-12-11`)

| Strategy / Benchmark | CAGR | Ann. Vol | Excess Sharpe | Max DD | Calmar | Worst Day | CVaR 99% | SPY Beta (HAC $t$) | CAPM Alpha (HAC $t$) | Modeled Cost (bps/yr) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1: Baseline Short CM30** | **+6.6%** | 10.0% | **+0.31** | -15.1% | +0.44 | -4.5% | -2.9% | +0.41 (+13.20) | +0.1% (+0.02) | 85 |
| **S2: Regime-Filtered Short CM30** | +2.7% | 7.7% | -0.11 | -12.2% | +0.22 | -3.8% | -2.4% | +0.24 (+7.36) | -2.6% (-0.87) | 121 |
| **S3A: Calendar Spread (Daily Outright)** | -4.2% | 9.1% | -0.84 | -22.7% | -0.19 | -5.0% | -2.5% | +0.07 (+2.51) | -8.2% (-1.91) | 843 |
| **S3C: Calendar Spread (Monthly Spread-Book)** | -1.2% | 10.9% | -0.40 | -23.4% | -0.05 | -6.8% | -2.7% | +0.13 (+3.90) | -5.5% (-1.11) | 628 |
| **S4: Static OTM Call (1.45x / 100%)** | +0.3% | 10.0% | -0.30 | -23.1% | +0.02 | -9.4% | -2.8% | +0.20 (+4.02) | -4.4% (-1.29) | 192 |
| **S4v2: Monetized Call (1.85x / 100% / $\Delta \ge 0.50$)** | +5.4% | 8.8% | +0.21 | **-11.6%** | **+0.47** | -4.0% | **-2.4%** | +0.36 (+11.72) | -0.8% (-0.32) | 192 |
| *Benchmark: SPY* | +10.1% | 17.6% | +0.42 | -24.5% | +0.41 | -5.9% | -4.0% | +1.00 | — | 0 |
| *Benchmark: SVXY (-0.5x ETP)* | +11.8% | 35.5% | +0.39 | -44.6% | +0.26 | -21.4% | -10.5% | +1.56 (+17.61) | +2.6% (+0.28) | — |

### In-Sample Discovery (`2013-08-19` to `2021-12-31`)

| Strategy / Benchmark | CAGR | Ann. Vol | Excess Sharpe | Max DD | Calmar | Worst Day | CVaR 99% | Skew | Modeled Cost (bps/yr) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1: Baseline Short CM30** | +1.3% | 11.4% | +0.13 | -28.0% | +0.05 | -16.1% | -3.9% | -6.49 | 87 |
| **S2: Regime-Filtered Short CM30** | +0.6% | 7.9% | +0.05 | **-11.4%** | +0.06 | -5.3% | -2.7% | -2.66 | 126 |
| **S3A: Calendar Spread (Daily Outright)** | -4.2% | 10.8% | -0.39 | -52.5% | -0.08 | -15.9% | -3.2% | -6.65 | 743 |
| **S3C: Calendar Spread (Monthly Spread-Book)** | -5.3% | 12.9% | -0.40 | -59.0% | -0.09 | -17.2% | -3.7% | -5.45 | 582 |
| **S4: Static OTM Call (1.45x / 100%)** | -0.2% | 15.2% | +0.03 | -34.2% | +0.00 | -25.5% | -3.2% | +2.39 | 228 |
| **S4v2: Monetized Call (1.85x / 100% / $\Delta \ge 0.50$)** | **+1.8%** | 9.1% | **+0.18** | -17.7% | **+0.10** | **-4.4%** | -2.8% | -1.69 | 210 |
| *Benchmark: SPY* | +15.5% | 16.7% | +0.91 | -33.7% | +0.46 | -10.9% | -4.6% | -0.72 | 0 |
| *Benchmark: SVXY (ETP, -1x $\rightarrow$ -0.5x)* | -6.4% | 61.2% | +0.32 | -95.2% | -0.07 | -83.0% | -19.8% | -5.84 | — |

---

## Visual Exhibits

### 1. Futures Curve Engine Validation & Regime Structure
![Curve and ETP Validation](reports/figures/01_curve_and_etp_validation.png)

### 2. Net Cumulative Wealth & Drawdowns (IS + OOS Holdout)
![Strategy Wealth and Drawdowns](reports/figures/02_strategy_wealth_and_drawdowns.png)

### 3. Volmageddon Option Monetization & Calendar Execution Audit
![Volmageddon Monetization and Spreadbook](reports/figures/03_volmageddon_monetization_and_spreadbook.png)

---

## Repository Architecture

```text
vrp-vix-term-structure/
├── notebooks/
│   ├── 01_data_audit_curve.ipynb         # Cboe VX contract ingestion, SOQ separation, roll validation
│   ├── 02_vrp_regime_eda.ipynb           # Variance-space VRP, Yang-Zhang RV, Samuelson betas, causality test
│   ├── 03_strategy_backtest.ipynb        # Frozen baseline: S1-S4, T+1 vs. T+2 lag & 2x slippage matrix
│   └── 04_stress_tests_etp_audit.ipynb   # Crisis replay, monthly spread-book S3C, S4v2 Pareto, HAC CAPM
├── src/
│   ├── config.py                         # Centralized paths, IS/OOS splits, BacktestConfig dataclass
│   ├── data_loader.py                    # Cached Cboe spot indices, holiday-aware VX crawler, Yahoo benchmarks
│   ├── curve_builder.py                  # SOQ isolation, VX1-VX6 stitching, contract-matched CM30/CM60/CM120
│   ├── signals.py                        # Strictly causal RV suite (CC/Parkinson/Yang-Zhang/HAR) & VRP features
│   ├── options_overlay.py                # Black-76 pricer + static (S4) & delta-monetized/trimmed (S4v2) overlays
│   └── backtester.py                     # Multi-leg futures engine, spread-book calendar, metrics & HAC CAPM
├── tests/
│   └── test_pipeline.py                  # 9 offline pytest checks (Black-76 parity, zero-lookahead, roll continuity)
├── reports/
│   ├── figures/                          # Auto-generated high-DPI PNG charts
│   └── *.csv                             # Exported IS/OOS, crisis replay, variance-drain & HAC CAPM tables
├── run_pipeline.py                       # Single-command reproducible CLI entry point
└── requirements.txt