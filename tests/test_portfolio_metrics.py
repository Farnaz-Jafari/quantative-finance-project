
import numpy as np
import pandas as pd
import pytest

from src.portfolio_metrics import (
    calculate_portfolio_metrics,
    calculate_sharpe_ratio,
    calculate_covariance_matrix,
    calculate_mean_returns,
    calculate_portfolio_variance,
    calculate_portfolio_daily_volatility,
    calculate_annualized_portfolio_volatility,
    calculate_annualized_mean_return,
)


def test_calculate_portfolio_metrics():
    returns = pd.DataFrame({
        "SPY": [0.01, 0.02, -0.01],
        "GLD": [0.02, 0.01, 0.03],
    })

    weights = {
        "SPY": 0.60,
        "GLD": 0.40,
    }

    result = calculate_portfolio_metrics(
        returns,
        weights,
    )

    portfolio_returns = (
        returns["SPY"] * 0.60
        + returns["GLD"] * 0.40
    )

    assert result["Mean Daily Return"] == pytest.approx(
        portfolio_returns.mean()
    )

    assert result["Daily Volatility"] == pytest.approx(
        portfolio_returns.std()
    )

    assert result["Annualized Mean Return"] == pytest.approx(
        portfolio_returns.mean() * 252
    )

    assert result["Annualized Volatility"] == pytest.approx(
        portfolio_returns.std() * np.sqrt(252)
    )


def test_calculate_portfolio_metrics_with_reordered_weights():
    returns = pd.DataFrame({
        "SPY": [0.01, 0.02, 0.03],
        "GLD": [0.02, 0.03, 0.01],
    })

    weights = {
        "GLD": 0.40,
        "SPY": 0.60,
    }

    result = calculate_portfolio_metrics(
        returns,
        weights,
    )

    expected_returns = (
        returns["GLD"] * 0.40
        + returns["SPY"] * 0.60
    )

    assert result["Mean Daily Return"] == pytest.approx(
        expected_returns.mean()
    )


def test_calculate_portfolio_metrics_rejects_invalid_weight_sum():
    returns = pd.DataFrame({
        "SPY": [0.01, 0.02],
        "GLD": [0.02, 0.03],
    })

    weights = {
        "SPY": 0.60,
        "GLD": 0.30,
    }

    with pytest.raises(ValueError):
        calculate_portfolio_metrics(returns, weights)


def test_calculate_portfolio_metrics_rejects_missing_assets():
    returns = pd.DataFrame({
        "SPY": [0.01, 0.02],
    })

    weights = {
        "SPY": 0.50,
        "GLD": 0.50,
    }

    with pytest.raises(ValueError):
        calculate_portfolio_metrics(returns, weights)


def test_calculate_sharpe_ratio():
    result = calculate_sharpe_ratio(
        annualized_mean_return=0.12,
        annualized_volatility=0.15,
        risk_free_rate=0.03,
    )

    expected = (0.12 - 0.03) / 0.15

    assert result == pytest.approx(expected)


def test_calculate_sharpe_ratio_rejects_zero_volatility():
    with pytest.raises(ValueError):
        calculate_sharpe_ratio(
            annualized_mean_return=0.10,
            annualized_volatility=0.0,
        )


def test_calculate_covariance_matrix():
    returns = pd.DataFrame({
        "SPY": [0.01, 0.02, 0.03],
        "GLD": [0.02, 0.01, 0.04],
    })

    result = calculate_covariance_matrix(returns)

    expected = returns.cov()

    pd.testing.assert_frame_equal(result, expected)


def test_calculate_mean_returns():
    returns = pd.DataFrame({
        "SPY": [0.01, 0.02, 0.03],
        "GLD": [0.02, 0.04, 0.06],
    })

    result = calculate_mean_returns(returns)

    expected = returns.mean()

    pd.testing.assert_series_equal(result, expected)


def test_calculate_portfolio_variance():
    covariance_matrix = pd.DataFrame(
        [
            [0.04, 0.01],
            [0.01, 0.09],
        ],
        index=["SPY", "GLD"],
        columns=["SPY", "GLD"],
    )

    weights = np.array([0.60, 0.40])

    result = calculate_portfolio_variance(
        covariance_matrix,
        weights,
    )

    expected = weights @ covariance_matrix.to_numpy() @ weights

    assert result == pytest.approx(expected)


def test_calculate_portfolio_daily_volatility():
    covariance_matrix = pd.DataFrame(
        [
            [0.04, 0.01],
            [0.01, 0.09],
        ],
        index=["SPY", "GLD"],
        columns=["SPY", "GLD"],
    )

    weights = np.array([0.60, 0.40])

    result = calculate_portfolio_daily_volatility(
        covariance_matrix,
        weights,
    )

    expected_variance = (
        weights @ covariance_matrix.to_numpy() @ weights
    )

    assert result == pytest.approx(np.sqrt(expected_variance))


def test_calculate_annualized_portfolio_volatility():
    daily_volatility = 0.01

    result = calculate_annualized_portfolio_volatility(
        daily_volatility,
        trading_days=252,
    )

    expected = 0.01 * np.sqrt(252)

    assert result == pytest.approx(expected)


def test_calculate_annualized_mean_return():
    mean_daily_returns = pd.Series({
        "SPY": 0.001,
        "GLD": 0.002,
    })

    weights = np.array([0.60, 0.40])

    result = calculate_annualized_mean_return(
        weights,
        mean_daily_returns,
        trading_days=252,
    )

    expected = (
        weights @ mean_daily_returns.to_numpy()
    ) * 252

    assert result == pytest.approx(expected)
