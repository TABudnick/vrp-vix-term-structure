"""
VRP & VIX Term-Structure Research Package.

Modules:
    - config          : Paths, IS/OOS splits, Cboe/Yahoo endpoints, BacktestConfig
    - data_loader     : Cached Cboe spot indices, VX futures CSV crawler, yfinance loaders
    - curve_builder   : SOQ separation, VX1-VX6 matrix, contract-matched constant-maturity sleeves
    - signals         : Causal realized volatility estimators, VRP & curve features
    - options_overlay : Black-76 European futures option pricer, static & monetized call hedges
    - backtester      : Multi-leg futures engine, monthly spread-book calendar, metrics & HAC CAPM
"""

from src.config import BacktestConfig, DEFAULT_CONFIG

__all__ = ["BacktestConfig", "DEFAULT_CONFIG"]
