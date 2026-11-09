
import pandas as pd
import pytest

from src import data_collection
from src.data_collection import download_market_data


def test_download_market_data_with_multiindex_columns(monkeypatch):
    dates = pd.to_datetime([
        "2020-01-03",
        "2020-01-02",
        "2020-01-01",
    ])

    columns = pd.MultiIndex.from_tuples([
        ("Close", "SPY"),
        ("Close", "GLD"),
        ("Open", "SPY"),
        ("Open", "GLD"),
    ])

    mock_data = pd.DataFrame(
        [
            [110.0, 210.0, 109.0, 209.0],
            [float("nan"), float("nan"), float("nan"), float("nan")],
            [100.0, 200.0, 99.0, 199.0],
        ],
        index=dates,
        columns=columns,
    )

    def mock_download(**kwargs):
        return mock_data

    monkeypatch.setattr(
        data_collection.yf,
        "download",
        mock_download,
    )

    result = download_market_data(
        tickers=["SPY", "GLD"],
        start_date="2020-01-01",
        end_date="2020-01-04",
    )

    expected = pd.DataFrame(
        {
            "SPY": [100.0, 110.0],
            "GLD": [200.0, 210.0],
        },
        index=pd.to_datetime([
            "2020-01-01",
            "2020-01-03",
        ]),
    )

    pd.testing.assert_frame_equal(result, expected)


def test_download_market_data_with_single_level_columns(monkeypatch):
    dates = pd.to_datetime([
        "2020-01-02",
        "2020-01-01",
    ])

    mock_data = pd.DataFrame(
        {
            "Close": [110.0, 100.0],
        },
        index=dates,
    )

    def mock_download(**kwargs):
        return mock_data

    monkeypatch.setattr(
        data_collection.yf,
        "download",
        mock_download,
    )

    result = download_market_data(
        tickers=["SPY"],
        start_date="2020-01-01",
        end_date="2020-01-03",
    )

    expected = pd.DataFrame(
        {
            "SPY": [100.0, 110.0],
        },
        index=pd.to_datetime([
            "2020-01-01",
            "2020-01-02",
        ]),
    )

    pd.testing.assert_frame_equal(result, expected)


def test_download_market_data_raises_error_when_data_is_empty(
    monkeypatch,
):
    mock_data = pd.DataFrame()

    def mock_download(**kwargs):
        return mock_data

    monkeypatch.setattr(
        data_collection.yf,
        "download",
        mock_download,
    )

    with pytest.raises(ValueError):
        download_market_data(
            tickers=["INVALID"],
            start_date="2020-01-01",
            end_date="2020-01-03",
        )
