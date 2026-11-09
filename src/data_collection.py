import yfinance as yf
import pandas as pd


def download_market_data(
    tickers: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """
    Download historical market prices for the requested assets.

    Parameters
    ----------
    tickers : list[str]
        List of asset ticker symbols.
    start_date : str
        Start date in YYYY-MM-DD format.
    end_date : str
        End date in YYYY-MM-DD format.

    Returns
    -------
    pd.DataFrame
        Historical adjusted closing prices for the assets.
    """

    data = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
    )

    if data.empty:
        raise ValueError(
            "No market data was downloaded. Check the ticker symbols "
            "and your internet connection."
        )

    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        if len(tickers) != 1:
            raise ValueError(
                "Unexpected single-level columns for multiple tickers."
            )

        prices = data[["Close"]].rename(
            columns={"Close": tickers[0]}
        )

    prices = prices.sort_index()
    prices.index = pd.to_datetime(prices.index)
    prices = prices.dropna(how="all")

    return prices
