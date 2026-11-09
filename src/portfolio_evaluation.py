
"""
Portfolio evaluation and out-of-sample performance analysis.

This module evaluates portfolio strategies using historical
training and testing periods. It also provides walk-forward
evaluation and portfolio weight stability analysis.
"""

import pandas as pd

from src.config import TRADING_DAYS, RISK_FREE_RATE
from src.portfolio_metrics import (
    calculate_portfolio_metrics,
    calculate_sharpe_ratio,
)
from src.portfolio_optimization import (
    optimize_minimum_variance_portfolio,
    optimize_maximum_sharpe_portfolio,
)


def evaluate_in_sample_out_of_sample(
    daily_returns: pd.DataFrame,
    train_start: str = "2020-01-01",
    train_end: str = "2024-12-31",
    test_start: str = "2025-01-01",
    test_end: str = "2025-12-31",
    trading_days: int = TRADING_DAYS,
    risk_free_rate: float = RISK_FREE_RATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate portfolio strategies on training and testing data.

    Portfolio weights are optimized using training data only.
    The resulting weights are then evaluated on both the training
    period and the unseen testing period.

    Parameters
    ----------
    daily_returns : pd.DataFrame
        Historical daily returns of the assets.

    train_start : str, default="2020-01-01"
        First date included in the training period.

    train_end : str, default="2024-12-31"
        Last date included in the training period.

    test_start : str, default="2025-01-01"
        First date included in the testing period.

    test_end : str, default="2025-12-31"
        Last date included in the testing period.

    trading_days : int, default=252
        Approximate number of trading days per year.

    risk_free_rate : float, default=0.03
        Annual risk-free rate expressed as a decimal.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        comparison_table:
            Performance comparison of Minimum Variance,
            Maximum Sharpe, and Equal Weight portfolios.
            Includes training and testing returns, volatility,
            and Sharpe ratios.

        training_weights:
            Portfolio weights estimated using training data.
            Each row represents a portfolio and each column
            represents an asset.

    Notes
    -----
    The testing data is not used during portfolio optimization.
    This helps evaluate how the strategies perform on unseen data.

    Daily returns should be calculated before splitting the data
    into training and testing periods. This preserves the first
    valid return in the testing period when the previous day's
    price is available.
    """

    train_returns = daily_returns.loc[
        train_start:train_end
    ]

    test_returns = daily_returns.loc[
        test_start:test_end
    ]

    if train_returns.empty or test_returns.empty:
        raise ValueError(
            "Training and testing periods must both contain data."
        )

    min_var_weights = optimize_minimum_variance_portfolio(
        train_returns
    )

    max_sharpe_weights = optimize_maximum_sharpe_portfolio(
        train_returns,
        trading_days=trading_days,
        risk_free_rate=risk_free_rate,
    )

    assets = train_returns.columns

    equal_weights = pd.Series(
        1 / len(assets),
        index=assets,
    )

    portfolios = {
        "Minimum Variance": min_var_weights,
        "Maximum Sharpe": max_sharpe_weights,
        "Equal Weight": equal_weights,
    }

    training_weights = pd.DataFrame(portfolios).T

    comparison_results = {}

    for portfolio_name, weights in portfolios.items():

        train_metrics = calculate_portfolio_metrics(
            train_returns,
            weights.to_dict(),
            trading_days=trading_days,
        )

        test_metrics = calculate_portfolio_metrics(
            test_returns,
            weights.to_dict(),
            trading_days=trading_days,
        )

        train_sharpe = calculate_sharpe_ratio(
            train_metrics["Annualized Mean Return"],
            train_metrics["Annualized Volatility"],
            risk_free_rate=risk_free_rate,
        )

        test_sharpe = calculate_sharpe_ratio(
            test_metrics["Annualized Mean Return"],
            test_metrics["Annualized Volatility"],
            risk_free_rate=risk_free_rate,
        )

        comparison_results[portfolio_name] = {
            "Training Return": train_metrics[
                "Annualized Mean Return"
            ],
            "Testing Return": test_metrics[
                "Annualized Mean Return"
            ],
            "Training Volatility": train_metrics[
                "Annualized Volatility"
            ],
            "Testing Volatility": test_metrics[
                "Annualized Volatility"
            ],
            "Training Sharpe": train_sharpe,
            "Testing Sharpe": test_sharpe,
        }

    comparison_table = pd.DataFrame(
        comparison_results
    ).T

    return comparison_table, training_weights


def run_walk_forward_evaluation(
    daily_returns: pd.DataFrame,
    evaluation_periods: list[dict],
    trading_days: int = TRADING_DAYS,
    risk_free_rate: float = RISK_FREE_RATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform walk-forward evaluation of portfolio strategies.

    For each evaluation period, portfolio weights are optimized
    using historical training data and evaluated on the following
    unseen testing year.

    Parameters
    ----------
    daily_returns : pd.DataFrame
        Historical daily returns of the assets.

    evaluation_periods : list[dict]
        List of evaluation periods. Each dictionary must contain:
        - "train_end": Last training date.
        - "test_year": Year used for testing.

    trading_days : int, default=252
        Approximate number of trading days per year.

    risk_free_rate : float, default=0.03
        Annual risk-free rate expressed as a decimal.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        walk_forward_table:
            Performance results for Minimum Variance,
            Maximum Sharpe, and Equal Weight portfolios.
            Indexed by testing year and portfolio name.

        walk_forward_weights_table:
            Optimized portfolio weights for each testing year.
            Each row represents a testing year.

    Notes
    -----
    The training period expands after each evaluation year.
    Testing data is never used to estimate portfolio weights.

    The Equal Weight portfolio is included as a benchmark.
    """

    if not evaluation_periods:
        raise ValueError(
            "At least one evaluation period must be provided."
        )

    walk_forward_results = []
    walk_forward_weights = []

    assets = daily_returns.columns

    for period in evaluation_periods:

        train_end = period["train_end"]
        test_year = period["test_year"]

        train_data = daily_returns.loc[:train_end]

        test_data = daily_returns.loc[
            f"{test_year}-01-01":f"{test_year}-12-31"
        ]

        if train_data.empty or test_data.empty:
            raise ValueError(
                "Training or testing data is empty "
                f"for year {test_year}."
            )

        min_var_weights = optimize_minimum_variance_portfolio(
            train_data
        )

        max_sharpe_weights = optimize_maximum_sharpe_portfolio(
            train_data,
            trading_days=trading_days,
            risk_free_rate=risk_free_rate,
        )

        equal_weights = pd.Series(
            1 / len(assets),
            index=assets,
        )

        weight_record = {
            "Testing Year": test_year,
        }

        for asset in assets:
            weight_record[
                f"Minimum Variance - {asset}"
            ] = min_var_weights[asset]

            weight_record[
                f"Maximum Sharpe - {asset}"
            ] = max_sharpe_weights[asset]

        walk_forward_weights.append(weight_record)

        portfolios = {
            "Minimum Variance": min_var_weights,
            "Maximum Sharpe": max_sharpe_weights,
            "Equal Weight": equal_weights,
        }

        for portfolio_name, weights in portfolios.items():

            metrics = calculate_portfolio_metrics(
                test_data,
                weights.to_dict(),
                trading_days=trading_days,
            )

            sharpe = calculate_sharpe_ratio(
                metrics["Annualized Mean Return"],
                metrics["Annualized Volatility"],
                risk_free_rate=risk_free_rate,
            )

            walk_forward_results.append({
                "Testing Year": test_year,
                "Portfolio": portfolio_name,
                "Annualized Return": metrics[
                    "Annualized Mean Return"
                ],
                "Annualized Volatility": metrics[
                    "Annualized Volatility"
                ],
                "Sharpe Ratio": sharpe,
            })

    walk_forward_table = pd.DataFrame(
        walk_forward_results
    ).set_index(["Testing Year", "Portfolio"])

    walk_forward_weights_table = pd.DataFrame(
        walk_forward_weights
    ).set_index("Testing Year")

    return walk_forward_table, walk_forward_weights_table


def analyze_weight_stability(
    walk_forward_weights: pd.DataFrame,
) -> pd.DataFrame:
    """
    Analyze the stability of optimized portfolio weights
    across walk-forward evaluation periods.

    Parameters
    ----------
    walk_forward_weights : pd.DataFrame
        Portfolio weights produced by
        run_walk_forward_evaluation().
        Expected column names follow the format:
        "Minimum Variance - GLD",
        "Maximum Sharpe - SPY", and so on.

    Returns
    -------
    pd.DataFrame
        Weight stability statistics for each portfolio strategy
        and asset, including mean, standard deviation, minimum,
        maximum, and range of allocation weights.

    Notes
    -----
    A smaller standard deviation and range indicate that
    portfolio allocations changed less across evaluation periods.

    This analysis describes historical weight variation.
    It does not guarantee that future portfolio weights
    will remain stable.
    """

    if walk_forward_weights.empty:
        raise ValueError(
            "Walk-forward weights cannot be empty."
        )

    stability_results = []

    for column in walk_forward_weights.columns:

        if " - " not in column:
            raise ValueError(
                f"Unexpected weight column name: {column}"
            )

        strategy, asset = column.split(" - ", maxsplit=1)

        weight_series = walk_forward_weights[column]

        stability_results.append({
            "Portfolio": strategy,
            "Asset": asset,
            "Mean Weight": weight_series.mean(),
            "Standard Deviation": weight_series.std(),
            "Minimum Weight": weight_series.min(),
            "Maximum Weight": weight_series.max(),
            "Weight Range": (
                weight_series.max() - weight_series.min()
            ),
        })

    stability_table = pd.DataFrame(
        stability_results
    ).set_index(["Portfolio", "Asset"])

    return stability_table
