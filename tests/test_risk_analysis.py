
import numpy as np
import pandas as pd
import pytest

from src.risk_analysis import calculate_risk_return_metrics


def test_calculate_risk_return_metrics():
    returns = pd.DataFrame({
        "SPY": [0.01, -0.01, 0.02],
        "GLD": [0.02, 0.00, -0.01],
    })

    result = calculate_risk_return_metrics(
        returns,
        trading_days=252,
    )

    expected_mean = returns.mean()
    expected_volatility = returns.std()

    assert result.loc["SPY", "Mean Daily Return"] == pytest.approx(
        expected_mean["SPY"]
    )

    assert result.loc["GLD", "Daily Volatility"] == pytest.approx(
        expected_volatility["GLD"]
    )

    assert result.loc["SPY", "Annualized Mean Return"] == pytest.approx(
        expected_mean["SPY"] * 252
    )

    assert result.loc["GLD", "Annualized Volatility"] == pytest.approx(
        expected_volatility["GLD"] * np.sqrt(252)
    )


def test_calculate_risk_return_metrics_custom_trading_days():
    returns = pd.DataFrame({
        "SPY": [0.01, 0.02, 0.03],
    })

    result = calculate_risk_return_metrics(
        returns,
        trading_days=250,
    )

    expected_annual_return = returns["SPY"].mean() * 250

    expected_annual_volatility = (
        returns["SPY"].std() * np.sqrt(250)
    )

    assert result.loc[
        "SPY", "Annualized Mean Return"
    ] == pytest.approx(expected_annual_return)

    assert result.loc[
        "SPY", "Annualized Volatility"
    ] == pytest.approx(expected_annual_volatility)


def test_calculate_risk_return_metrics_with_missing_values():
    returns = pd.DataFrame({
        "SPY": [0.01, np.nan, 0.03],
    })

    result = calculate_risk_return_metrics(returns)

    assert result.loc[
        "SPY", "Mean Daily Return"
    ] == pytest.approx(0.02)

    assert result.loc[
        "SPY", "Annualized Mean Return"
    ] == pytest.approx(0.02 * 252)
