
import numpy as np
import pandas as pd
import pytest

from src.returns import (
    calculate_daily_returns,
    calculate_cumulative_returns,
)


def test_calculate_daily_returns():
    prices = pd.DataFrame({
        "SPY": [100, 110, 99, 108.9],
        "GLD": [200, 210, 220.5, 220.5],
    })

    result = calculate_daily_returns(prices)

    expected = pd.DataFrame({
        "SPY": [np.nan, 0.10, -0.10, 0.10],
        "GLD": [np.nan, 0.05, 0.05, 0.00],
    })

    pd.testing.assert_frame_equal(result, expected)


def test_calculate_daily_returns_preserves_missing_prices():
    prices = pd.DataFrame({
        "SPY": [100, 110, np.nan, 121],
    })

    result = calculate_daily_returns(prices)

    assert pd.isna(result.loc[0, "SPY"])
    assert pd.isna(result.loc[2, "SPY"])
    assert pd.isna(result.loc[3, "SPY"])


def test_calculate_cumulative_returns():
    daily_returns = pd.DataFrame({
        "SPY": [np.nan, 0.10, -0.10, 0.20],
        "GLD": [np.nan, 0.05, 0.05, 0.00],
    })

    result = calculate_cumulative_returns(daily_returns)

    expected = pd.DataFrame({
        "SPY": [np.nan, 0.10, -0.01, 0.188],
        "GLD": [np.nan, 0.05, 0.1025, 0.1025],
    })

    pd.testing.assert_frame_equal(result, expected)


def test_calculate_cumulative_returns_preserves_initial_nan():
    daily_returns = pd.DataFrame({
        "SPY": [np.nan, 0.10, 0.05],
    })

    result = calculate_cumulative_returns(daily_returns)

    assert pd.isna(result.iloc[0, 0])
    assert result.iloc[1, 0] == pytest.approx(0.10)
    assert result.iloc[2, 0] == pytest.approx(0.155)
