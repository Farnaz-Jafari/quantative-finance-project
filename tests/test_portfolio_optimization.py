
"""
Tests for portfolio optimization functions.
"""

import numpy as np
import pandas as pd

from src.portfolio_optimization import (
    calculate_portfolios_performance,
    generate_random_portfolios,
    identify_efficient_portfolios,
    optimize_maximum_return_portfolio,
    optimize_maximum_sharpe_portfolio,
    optimize_minimum_variance_for_target_return,
    optimize_minimum_variance_portfolio,
)


def create_sample_returns() -> pd.DataFrame:
    """
    Create reproducible synthetic daily returns for three assets.

    Returns
    -------
    pd.DataFrame
        Synthetic daily returns for GLD, SPY, and TLT.
    """

    rng = np.random.default_rng(42)

    number_of_days = 1000

    returns = rng.normal(
        loc=[0.0004, 0.0006, 0.0002],
        scale=[0.01, 0.015, 0.008],
        size=(number_of_days, 3),
    )

    return pd.DataFrame(
        returns,
        columns=["GLD", "SPY", "TLT"],
    )


def assert_valid_weights(weights: pd.Series) -> None:
    """
    Check that portfolio weights satisfy long-only constraints.

    Parameters
    ----------
    weights : pd.Series
        Portfolio weights to validate.
    """

    assert np.isclose(weights.sum(), 1.0)
    assert (weights >= -1e-6).all()
    assert (weights <= 1 + 1e-6).all()


def test_generate_random_portfolios():
    """Test that random portfolios have valid weights."""

    weights = generate_random_portfolios(
        number_of_portfolios=100,
        number_of_assets=3,
        seed=42,
    )

    assert weights.shape == (100, 3)
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert (weights >= 0).all()


def test_minimum_variance_optimization():
    """Test minimum variance optimization constraints."""

    returns = create_sample_returns()

    weights = optimize_minimum_variance_portfolio(returns)

    assert_valid_weights(weights)
    assert list(weights.index) == list(returns.columns)


def test_maximum_return_optimization():
    """Test maximum return optimization constraints."""

    returns = create_sample_returns()

    weights = optimize_maximum_return_portfolio(returns)

    assert_valid_weights(weights)
    assert list(weights.index) == list(returns.columns)


def test_maximum_sharpe_optimization():
    """Test maximum Sharpe ratio optimization constraints."""

    returns = create_sample_returns()

    weights = optimize_maximum_sharpe_portfolio(returns)

    assert_valid_weights(weights)
    assert list(weights.index) == list(returns.columns)


def test_target_return_optimization():
    """Test minimum variance optimization for a feasible target return."""

    returns = create_sample_returns()

    mean_returns = returns.mean()
    cov_matrix = returns.cov()

    target_return = 0.06

    weights = optimize_minimum_variance_for_target_return(
        mean_returns=mean_returns,
        cov_matrix=cov_matrix,
        target_return=target_return,
    )

    assert_valid_weights(weights)

    achieved_return = (
        weights.to_numpy() @ mean_returns.to_numpy()
    ) * 252

    assert np.isclose(
        achieved_return,
        target_return,
        atol=1e-5,
    )


def test_portfolio_performance_calculation():
    """Test performance calculations for multiple portfolios."""

    returns = create_sample_returns()

    weights = generate_random_portfolios(
        number_of_portfolios=100,
        number_of_assets=3,
    )

    performance = calculate_portfolios_performance(
        weights=weights,
        mean_returns=returns.mean(),
        cov_matrix=returns.cov(),
    )

    assert performance.shape == (100, 3)

    expected_columns = [
        "Annualized Return",
        "Annualized Volatility",
        "Sharpe Ratio",
    ]

    assert list(performance.columns) == expected_columns
    assert np.isfinite(performance.to_numpy()).all()
    assert (performance["Annualized Volatility"] >= 0).all()


def test_identify_efficient_portfolios():
    """Test that dominated portfolios are excluded."""

    performance = pd.DataFrame({
        "Annualized Return": [0.10, 0.12, 0.095, 0.09],
        "Annualized Volatility": [0.10, 0.15, 0.12, 0.11],
        "Sharpe Ratio": [0.7, 0.6, 0.65, 0.55],
    })

    efficient = identify_efficient_portfolios(performance)

    # Portfolio 4 is dominated by Portfolio 1.
    # Portfolio 3 is dominated by Portfolio 1 as well.
    assert len(efficient) == 2
    assert 0 in efficient.index
    assert 1 in efficient.index
