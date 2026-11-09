
"""
Portfolio metrics and statistical calculations.

This module provides functions for calculating portfolio
returns, volatility, variance, covariance, and Sharpe ratio.
"""

import numpy as np
import pandas as pd


def calculate_portfolio_metrics(
    returns: pd.DataFrame,
    weights: dict[str, float],
    trading_days: int = 252,
) -> pd.Series:
    """
    Calculate daily and annualized return and volatility metrics
    for a portfolio.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily returns of individual assets, with assets as columns.

    weights : dict[str, float]
        Portfolio allocation weights. The weights must sum to 1.

    trading_days : int, default=252
        Approximate number of trading days per year.

    Returns
    -------
    pd.Series
        Portfolio mean daily return, daily volatility,
        annualized mean return, and annualized volatility.

    Notes
    -----
    Annualized mean return is calculated as the mean daily return
    multiplied by the number of trading days.
    Annualized volatility is calculated using the square root
    of the number of trading days.
    """

    weights_series = pd.Series(weights, dtype=float)

    if not np.isclose(weights_series.sum(), 1.0):
        raise ValueError("Portfolio weights must sum to 1.")

    if not weights_series.index.isin(returns.columns).all():
        raise ValueError(
            "Some assets are missing from the returns data."
        )

    portfolio_returns = (
        returns[weights_series.index]
        .dropna()
        .dot(weights_series)
    )

    mean_daily_return = portfolio_returns.mean()
    daily_volatility = portfolio_returns.std()

    annualized_mean_return = mean_daily_return * trading_days
    annualized_volatility = daily_volatility * np.sqrt(trading_days)

    return pd.Series({
        "Mean Daily Return": mean_daily_return,
        "Daily Volatility": daily_volatility,
        "Annualized Mean Return": annualized_mean_return,
        "Annualized Volatility": annualized_volatility,
    })


def calculate_sharpe_ratio(
    annualized_mean_return: float,
    annualized_volatility: float,
    risk_free_rate: float = 0.03,
) -> float:
    """
    Calculate the annualized Sharpe ratio of a portfolio.

    Parameters
    ----------
    annualized_mean_return : float
        Annualized arithmetic mean portfolio return.

    annualized_volatility : float
        Annualized portfolio volatility.

    risk_free_rate : float, default=0.03
        Annual risk-free rate expressed as a decimal.

    Returns
    -------
    float
        Sharpe ratio, representing excess return per unit of risk.

    Notes
    -----
    A higher Sharpe ratio indicates better risk-adjusted performance.
    """

    if np.isclose(annualized_volatility, 0):
        raise ValueError("Annualized volatility cannot be zero.")

    return (
        annualized_mean_return - risk_free_rate
    ) / annualized_volatility


def calculate_covariance_matrix(
    returns: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate the covariance matrix of asset returns.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily returns of individual assets.

    Returns
    -------
    pd.DataFrame
        Covariance matrix describing how asset returns
        vary together.
    """

    return returns.cov()


def calculate_mean_returns(
    returns: pd.DataFrame,
) -> pd.Series:
    """
    Calculate the mean daily return of each asset.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily returns of individual assets.

    Returns
    -------
    pd.Series
        Mean daily return for each asset.
    """

    return returns.mean()


def calculate_portfolio_variance(
    cov_matrix: pd.DataFrame,
    weights: np.ndarray,
) -> float:
    """
    Calculate the daily variance of a portfolio.

    Parameters
    ----------
    cov_matrix : pd.DataFrame
        Covariance matrix of asset returns.

    weights : np.ndarray
        Portfolio weights in the same order as the
        covariance matrix rows and columns.

    Returns
    -------
    float
        Daily portfolio variance.

    Notes
    -----
    Portfolio variance is calculated as:

        w.T @ Covariance_Matrix @ w
    """

    covariance_array = cov_matrix.to_numpy()

    portfolio_variance = (
        weights @ covariance_array @ weights
    )

    return float(portfolio_variance)


def calculate_portfolio_daily_volatility(
    cov_matrix: pd.DataFrame,
    weights: np.ndarray,
) -> float:
    """
    Calculate the daily volatility of a portfolio.

    Parameters
    ----------
    cov_matrix : pd.DataFrame
        Covariance matrix of asset returns.

    weights : np.ndarray
        Portfolio weights in the same asset order
        as the covariance matrix.

    Returns
    -------
    float
        Daily portfolio volatility, calculated as
        the square root of portfolio variance.
    """

    portfolio_variance = calculate_portfolio_variance(
        cov_matrix,
        weights,
    )

    return float(np.sqrt(max(portfolio_variance, 0.0)))


def calculate_annualized_portfolio_volatility(
    daily_volatility: float,
    trading_days: int = 252,
) -> float:
    """
    Annualize portfolio volatility.

    Parameters
    ----------
    daily_volatility : float
        Daily portfolio standard deviation.

    trading_days : int, default=252
        Approximate number of trading days per year.

    Returns
    -------
    float
        Annualized portfolio volatility.

    Notes
    -----
    Annualized volatility is calculated by multiplying
    daily volatility by the square root of trading days.
    """

    return float(daily_volatility * np.sqrt(trading_days))


def calculate_annualized_mean_return(
    weights: np.ndarray,
    mean_daily_returns: pd.Series,
    trading_days: int = 252,
) -> float:
    """
    Calculate the annualized arithmetic mean return of a portfolio.

    Parameters
    ----------
    weights : np.ndarray
        Portfolio weights in the same order as mean_daily_returns.

    mean_daily_returns : pd.Series
        Mean daily returns of individual assets.

    trading_days : int, default=252
        Approximate number of trading days per year.

    Returns
    -------
    float
        Annualized arithmetic mean portfolio return.
    """

    annualized_return = (
        weights @ mean_daily_returns.to_numpy()
    ) * trading_days

    return float(annualized_return)
