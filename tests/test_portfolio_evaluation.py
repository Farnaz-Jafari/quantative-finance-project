
import numpy as np
import pandas as pd

from src.portfolio_evaluation import (
    evaluate_in_sample_out_of_sample,
    run_walk_forward_evaluation,
    analyze_weight_stability,
)


def create_sample_returns():
    """
    Create reproducible synthetic daily returns for three assets.

    The data covers 2020–2025 and is used to test portfolio
    evaluation without downloading real market data.
    """
    rng = np.random.default_rng(seed=42)

    dates = pd.bdate_range(
        start="2020-01-01",
        end="2025-12-31",
    )

    mean_returns = [0.0005, 0.0004, 0.0002]
    standard_deviations = [0.008, 0.010, 0.006]

    data = rng.normal(
        loc=mean_returns,
        scale=standard_deviations,
        size=(len(dates), 3),
    )

    return pd.DataFrame(
        data,
        index=dates,
        columns=["GLD", "SPY", "TLT"],
    )


def test_evaluate_in_sample_out_of_sample():
    daily_returns = create_sample_returns()

    comparison_table, training_weights = (
        evaluate_in_sample_out_of_sample(
            daily_returns=daily_returns,
            train_start="2020-01-01",
            train_end="2024-12-31",
            test_start="2025-01-01",
            test_end="2025-12-31",
        )
    )

    # Three strategies should be evaluated
    assert len(comparison_table) == 3

    # Three strategies should have optimized or benchmark weights
    assert len(training_weights) == 3

    # All three assets should be represented
    assert set(training_weights.columns) == {
        "GLD", "SPY", "TLT"
    }

    # Portfolio weights must sum to 1
    np.testing.assert_allclose(
        training_weights.sum(axis=1).values,
        np.ones(3),
        atol=1e-6,
    )


def test_run_walk_forward_evaluation():
    daily_returns = create_sample_returns()

    evaluation_periods = [
        {"train_end": "2022-12-31", "test_year": 2023},
        {"train_end": "2023-12-31", "test_year": 2024},
        {"train_end": "2024-12-31", "test_year": 2025},
    ]

    walk_forward_table, walk_forward_weights = (
        run_walk_forward_evaluation(
            daily_returns=daily_returns,
            evaluation_periods=evaluation_periods,
        )
    )

    # Three strategies should be evaluated in each of three years
    assert len(walk_forward_table) == 9

    # One row of weights should exist for each testing year
    assert len(walk_forward_weights) == 3

    # Each strategy's portfolio weights should sum to 1.
    for strategy in ["Minimum Variance", "Maximum Sharpe"]:
        strategy_columns = [
            column
            for column in walk_forward_weights.columns
            if column.startswith(f"{strategy} - ")
        ]

        np.testing.assert_allclose(
            walk_forward_weights[strategy_columns].sum(axis=1).values,
            np.ones(3),
            atol=1e-6,
        )

    # All three testing years should be present
    assert set(walk_forward_weights.index) == {
        2023, 2024, 2025
    }


def test_analyze_weight_stability():
    # Example weights from three walk-forward evaluation periods
    weights = pd.DataFrame(
        {
            "Minimum Variance - GLD": [0.35, 0.37, 0.36],
            "Minimum Variance - SPY": [0.25, 0.27, 0.26],
            "Minimum Variance - TLT": [0.40, 0.36, 0.38],
            "Maximum Sharpe - GLD": [0.53, 0.48, 0.55],
            "Maximum Sharpe - SPY": [0.47, 0.52, 0.45],
            "Maximum Sharpe - TLT": [0.00, 0.00, 0.00],
        },
        index=[2023, 2024, 2025],
    )

    stability_table = analyze_weight_stability(weights)

    # Both strategies and all three assets should be represented.
    expected_index = {
        ("Minimum Variance", "GLD"),
        ("Minimum Variance", "SPY"),
        ("Minimum Variance", "TLT"),
        ("Maximum Sharpe", "GLD"),
        ("Maximum Sharpe", "SPY"),
        ("Maximum Sharpe", "TLT"),
    }

    assert set(stability_table.index) == expected_index

    # Stability statistics should be available
    expected_columns = {
        "Mean Weight",
        "Standard Deviation",
        "Minimum Weight",
        "Maximum Weight",
        "Weight Range",
    }

    assert expected_columns.issubset(
        set(stability_table.columns)
    )

    # The weight range cannot be negative
    assert (stability_table["Weight Range"] >= 0).all()
