"""
Central configuration for the quantitative finance project.

This module stores shared parameters used across
data collection, portfolio analysis, and evaluation.
"""

# Market data configuration
TICKERS = ["SPY", "TLT", "GLD"]

START_DATE = "2020-01-01"
END_DATE = "2026-01-01"


# Financial calculation settings
TRADING_DAYS = 252

RISK_FREE_RATE = 0.03