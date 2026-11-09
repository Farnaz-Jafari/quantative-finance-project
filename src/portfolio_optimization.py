
"""
Portfolio optimization algorithms and efficient frontier analysis.

This module provides functions for finding optimal portfolio
allocations, generating random portfolios, and identifying
efficient portfolios based on return and risk.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import TRADING_DAYS, RISK_FREE_RATE
from src.portfolio_metrics import (
    calculate_annualized_mean_return,
    calculate_annualized_portfolio_volatility,
    calculate_covariance_matrix,
    calculate_mean_returns,
    calculate_portfolio_daily_volatility,
)


def objective_function(
    weights: np.ndarray,
    cov_matrix: pd.DataFrame,
) -> float:
    """
    Define the objective function for minimum variance optimization.

    Parameters
    ----------
    weights : np.ndarray
        Portfolio allocation weights.

    cov_matrix : pd.DataFrame
        Covariance matrix of asset daily returns.

    Returns
    -------
    float
        Portfolio daily variance, scaled for numerical stability.

    Notes
    -----
    The optimization algorithm minimizes this function subject
    to the portfolio constraints.
    """

    covariance_array = cov_matrix.to_numpy()

    portfolio_variance = (
        weights @ covariance_array @ weights
    )

    return float(portfolio_variance * 10000)


def optimize_minimum_variance_portfolio(
    returns: pd.DataFrame,
) -> pd.Series:
    """
    Find the long-only portfolio with the minimum variance.

    Parameters
    ----------
    returns : pd.DataFrame
        Historical daily returns of the assets.
        Each column represents one asset.

    Returns
    -------
    pd.Series
        Optimized portfolio weights indexed by asset ticker.

    Notes
    -----
    The optimization uses Sequential Least Squares Programming
    (SLSQP), with the following constraints:

    - All weights must be between 0 and 1.
    - The sum of portfolio weights must equal 1.

    Short selling is not allowed.
    """

    cov_matrix = calculate_covariance_matrix(returns)

    number_of_assets = len(returns.columns)

    initial_weights = np.full(
        number_of_assets,
        1 / number_of_assets,
    )

    constraints = [
        {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
    ]

    bounds = [(0, 1)] * number_of_assets

    result = minimize(
        objective_function,
        initial_weights,
        args=(cov_matrix,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    if not result.success:
        raise RuntimeError(
            f"Minimum variance optimization failed: {result.message}"
        )

    return pd.Series(
        result.x,
        index=returns.columns,
        name="Minimum Variance Weights",
    )


def optimize_minimum_variance_for_target_return(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    target_return: float,
    trading_days: int = TRADING_DAYS,
) -> pd.Series:
    """
    Find the minimum-volatility portfolio for a specified
    annualized target return.

    Parameters
    ----------
    mean_returns : pd.Series
        Mean daily return of each asset, indexed by ticker.

    cov_matrix : pd.DataFrame
        Covariance matrix of asset daily returns.

    target_return : float
        Desired annualized arithmetic mean portfolio return,
        expressed as a decimal.

    trading_days : int, default=252
        Approximate number of trading days per year.

    Returns
    -------
    pd.Series
        Portfolio weights that minimize variance while meeting
        the target return.

    Notes
    -----
    The optimization is subject to:

    - Portfolio weights summing to 1.
    - Annualized portfolio return equaling target_return.
    - Each weight being between 0 and 1.

    If the target return is infeasible under these constraints,
    the optimization raises a RuntimeError.
    """

    number_of_assets = len(mean_returns)

    initial_weights = np.full(
        number_of_assets,
        1 / number_of_assets,
    )

    constraints = [
        {
            "type": "eq",
            "fun": lambda weights: np.sum(weights) - 1,
        },
        {
            "type": "eq",
            "fun": lambda weights: (
                calculate_annualized_mean_return(
                    weights,
                    mean_returns,
                    trading_days,
                ) - target_return
            ),
        },
    ]

    bounds = [(0, 1)] * number_of_assets

    result = minimize(
        objective_function,
        initial_weights,
        args=(cov_matrix,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    if not result.success:
        raise RuntimeError(
            "Target-return optimization failed: "
            f"{result.message}"
        )

    return pd.Series(
        result.x,
        index=mean_returns.index,
        name="Target Return Weights",
    )


def objective_maximum_return(
    weights: np.ndarray,
    mean_daily_returns: pd.Series,
    trading_days: int = TRADING_DAYS,
) -> float:
    """
    Define the objective function for maximum return optimization.

    Parameters
    ----------
    weights : np.ndarray
        Portfolio allocation weights.

    mean_daily_returns : pd.Series
        Mean daily returns of individual assets.

    trading_days : int, default=252
        Approximate number of trading days per year.

    Returns
    -------
    float
        Negative annualized arithmetic mean portfolio return.

    Notes
    -----
    The return is negated because scipy.optimize.minimize()
    minimizes its objective function.
    """

    annualized_return = calculate_annualized_mean_return(
        weights,
        mean_daily_returns,
        trading_days,
    )

    return -annualized_return


def optimize_maximum_return_portfolio(
    returns: pd.DataFrame,
    trading_days: int = TRADING_DAYS,
) -> pd.Series:
    """
    Find the long-only portfolio with the maximum expected
    annualized arithmetic mean return.

    Parameters
    ----------
    returns : pd.DataFrame
        Historical daily returns of the assets.

    trading_days : int, default=252
        Approximate number of trading days per year.

    Returns
    -------
    pd.Series
        Optimized portfolio weights indexed by asset ticker.

    Notes
    -----
    The weights must sum to 1 and each weight must be between
    0 and 1. Short selling is not allowed.

    Under these constraints, the solution will generally allocate
    all weight to the asset with the highest estimated mean return.
    """

    mean_daily_returns = calculate_mean_returns(returns)

    number_of_assets = len(returns.columns)

    initial_weights = np.full(
        number_of_assets,
        1 / number_of_assets,
    )

    constraints = [
        {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
    ]

    bounds = [(0, 1)] * number_of_assets

    result = minimize(
        objective_maximum_return,
        initial_weights,
        args=(mean_daily_returns, trading_days),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    if not result.success:
        raise RuntimeError(
            f"Maximum return optimization failed: {result.message}"
        )

    return pd.Series(
        result.x,
        index=returns.columns,
        name="Maximum Return Weights",
    )


def objective_maximum_sharpe(
    weights: np.ndarray,
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    trading_days: int = TRADING_DAYS,
    risk_free_rate: float = RISK_FREE_RATE,
) -> float:
    """
    Define the objective function for maximum Sharpe ratio optimization.

    Parameters
    ----------
    weights : np.ndarray
        Portfolio allocation weights.

    mean_returns : pd.Series
        Mean daily returns of individual assets.

    cov_matrix : pd.DataFrame
        Covariance matrix of asset daily returns.

    trading_days : int, default=252
        Approximate number of trading days per year.

    risk_free_rate : float, default=0.03
        Annual risk-free rate expressed as a decimal.

    Returns
    -------
    float
        Negative annualized Sharpe ratio.

    Notes
    -----
    The negative Sharpe ratio is returned because the optimizer
    minimizes the objective function.
    """

    annualized_return = calculate_annualized_mean_return(
        weights,
        mean_returns,
        trading_days,
    )

    daily_volatility = calculate_portfolio_daily_volatility(
        cov_matrix,
        weights,
    )

    annualized_volatility = calculate_annualized_portfolio_volatility(
        daily_volatility,
        trading_days,
    )

    if np.isclose(annualized_volatility, 0):
        return 1e10

    sharpe_ratio = (
        annualized_return - risk_free_rate
    ) / annualized_volatility

    return -float(sharpe_ratio)


def optimize_maximum_sharpe_portfolio(
    returns: pd.DataFrame,
    trading_days: int = TRADING_DAYS,
    risk_free_rate: float = RISK_FREE_RATE,
) -> pd.Series:
    """
    Find the long-only portfolio with the maximum annualized
    Sharpe ratio.

    Parameters
    ----------
    returns : pd.DataFrame
        Historical daily returns of the assets.

    trading_days : int, default=252
        Approximate number of trading days per year.

    risk_free_rate : float, default=0.03
        Annual risk-free rate expressed as a decimal.

    Returns
    -------
    pd.Series
        Optimized portfolio weights indexed by asset ticker.

    Notes
    -----
    The optimization uses SLSQP with the constraints that
    weights sum to 1 and each weight lies between 0 and 1.
    Short selling is not allowed.
    """

    mean_returns = calculate_mean_returns(returns)
    cov_matrix = calculate_covariance_matrix(returns)

    number_of_assets = len(returns.columns)

    initial_weights = np.full(
        number_of_assets,
        1 / number_of_assets,
    )

    constraints = [
        {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
    ]

    bounds = [(0, 1)] * number_of_assets

    result = minimize(
        objective_maximum_sharpe,
        initial_weights,
        args=(
            mean_returns,
            cov_matrix,
            trading_days,
            risk_free_rate,
        ),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    if not result.success:
        raise RuntimeError(
            f"Maximum Sharpe optimization failed: {result.message}"
        )

    return pd.Series(
        result.x,
        index=returns.columns,
        name="Maximum Sharpe Weights",
    )


def generate_random_portfolios(
    number_of_portfolios: int,
    number_of_assets: int,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate random long-only portfolio weights.

    Parameters
    ----------
    number_of_portfolios : int
        Number of random portfolios to generate.

    number_of_assets : int
        Number of assets in each portfolio.

    seed : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Two-dimensional array in which each row represents
        a portfolio and each column represents an asset weight.

    Notes
    -----
    Weights are sampled from a Dirichlet distribution.
    Each generated portfolio has non-negative weights
    that sum to 1.
    """

    if number_of_portfolios <= 0 or number_of_assets <= 0:
        raise ValueError(
            "The number of portfolios and assets must be positive."
        )

    rng = np.random.default_rng(seed)

    weights = rng.dirichlet(
        np.ones(number_of_assets),
        size=number_of_portfolios,
    )

    return weights


def calculate_portfolios_performance(
    weights: np.ndarray,
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    trading_days: int = TRADING_DAYS,
    risk_free_rate: float = RISK_FREE_RATE,
) -> pd.DataFrame:
    """
    Calculate annualized return, volatility, and Sharpe ratio
    for multiple portfolios.

    Parameters
    ----------
    weights : np.ndarray
        Two-dimensional array of portfolio weights.
        Each row represents one portfolio.

    mean_returns : pd.Series
        Mean daily returns of individual assets.

    cov_matrix : pd.DataFrame
        Covariance matrix of asset daily returns.

    trading_days : int, default=252
        Approximate number of trading days per year.

    risk_free_rate : float, default=0.03
        Annual risk-free rate expressed as a decimal.

    Returns
    -------
    pd.DataFrame
        Performance metrics for each portfolio, including
        annualized return, annualized volatility, and Sharpe ratio.
    """

    mean_return_array = mean_returns.to_numpy()
    covariance_array = cov_matrix.to_numpy()

    annualized_returns = (
        weights @ mean_return_array
    ) * trading_days

    daily_variances = np.einsum(
        "ij,jk,ik->i",
        weights,
        covariance_array,
        weights,
    )

    annualized_volatilities = (
        np.sqrt(np.maximum(daily_variances, 0))
        * np.sqrt(trading_days)
    )

    sharpe_ratios = np.divide(
        annualized_returns - risk_free_rate,
        annualized_volatilities,
        out=np.full_like(annualized_returns, np.nan, dtype=float),
        where=~np.isclose(annualized_volatilities, 0),
    )

    return pd.DataFrame({
        "Annualized Return": annualized_returns,
        "Annualized Volatility": annualized_volatilities,
        "Sharpe Ratio": sharpe_ratios,
    })


def identify_efficient_portfolios(
    portfolio_performance: pd.DataFrame,
) -> pd.DataFrame:
    """
    Identify non-dominated portfolios based on return and volatility.

    Parameters
    ----------
    portfolio_performance : pd.DataFrame
        Portfolio performance data containing the columns
        'Annualized Return' and 'Annualized Volatility'.

    Returns
    -------
    pd.DataFrame
        Subset of portfolios that are not dominated by another
        portfolio in terms of higher return and lower volatility.

    Notes
    -----
    A portfolio is dominated if another portfolio has:
    - Equal or higher annualized return.
    - Equal or lower annualized volatility.
    - At least one strictly better metric.

    This function identifies the efficient portfolios only
    among the portfolios supplied to it.
    """

    required_columns = {
        "Annualized Return",
        "Annualized Volatility",
    }

    if not required_columns.issubset(portfolio_performance.columns):
        raise ValueError(
            "The input must contain 'Annualized Return' "
            "and 'Annualized Volatility' columns."
        )

    performance = portfolio_performance[
        ["Annualized Return", "Annualized Volatility"]
    ]

    if performance.isna().any().any():
        raise ValueError(
            "Portfolio performance contains missing values."
        )

    annualized_returns = performance[
        "Annualized Return"
    ].to_numpy()

    annualized_volatilities = performance[
        "Annualized Volatility"
    ].to_numpy()

    efficient_mask = np.ones(
        len(portfolio_performance),
        dtype=bool,
    )

    for i in range(len(portfolio_performance)):
        dominated = (
            (annualized_returns >= annualized_returns[i])
            & (annualized_volatilities <= annualized_volatilities[i])
            & (
                (annualized_returns > annualized_returns[i])
                | (annualized_volatilities < annualized_volatilities[i])
            )
        )

        if dominated.any():
            efficient_mask[i] = False

    return portfolio_performance.loc[efficient_mask].copy()
