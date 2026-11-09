import pandas as pd
import numpy as np

def calculate_risk_return_metrics(
        returns: pd.DataFrame,
        trading_days = 252,
) -> pd.DataFrame:
    """
    Calculate daily and annualized return and volatility metrics

    Parameters:
    ----------
    returns: pd.dataFrame
    Daily simple returns for each asset

    trading_days: int
    Approximate number of trading days per year

    Returns:
    -------
    pd.DataFrame
    Risk and return metrics for each asset
    """

    mean_daily_return = returns.mean()
    daily_volatility = returns.std()

    mean_annual_return = mean_daily_return * trading_days
    annual_volatility = daily_volatility * np.sqrt(trading_days)

    metrics = pd.DataFrame({
        "Mean Daily Return": mean_daily_return,
        "Daily Volatility": daily_volatility,
        "Annualized Mean Return": mean_annual_return,
        "Annualized Volatility": annual_volatility,
    })

    return metrics