import pandas as pd

def calculate_daily_returns(
        prices: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate daily simple returns from historical prices

    Parameters:
    ----------
    prices: pd.DataFrame
    Historical prices, with dates as the index and assets as columns

    Returns:
    -------
    pd.DataFrame
    Daily simple returns for each asset
    """

    returns = prices.pct_change(fill_method=None) 

    return returns


def calculate_cumulative_returns(
        returns : pd.DataFrame,
) -> pd.DataFrame:

    cumulative_returns = (returns + 1).cumprod()
    cumulative_returns = cumulative_returns.where(returns.notna()) - 1

    return cumulative_returns