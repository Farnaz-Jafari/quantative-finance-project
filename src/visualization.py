
"""
Visualization functions for quantitative portfolio analysis.

This module is responsible for creating and saving charts.
It does not perform portfolio calculations or optimization.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_efficient_frontier(
    random_portfolios: pd.DataFrame,
    efficient_portfolios: pd.DataFrame,
    exact_frontier: pd.DataFrame,
    output_path: str = "outputs/figures/exact_efficient_frontier.png",
    show: bool = True,
) -> None:
    """
    Plot the approximate and exact efficient frontiers.

    Parameters
    ----------
    random_portfolios : pd.DataFrame
        Performance metrics of randomly generated portfolios.

    efficient_portfolios : pd.DataFrame
        Subset of random portfolios identified as approximately efficient.

    exact_frontier : pd.DataFrame
        Portfolio volatility and return values calculated
        along the exact efficient frontier.

    output_path : str, default="outputs/figures/exact_efficient_frontier.png"
        Location where the figure will be saved.

    show : bool, default=True
        Whether to display the figure after saving it.
    """

    required_columns = {
        "Annualized Volatility",
        "Annualized Return",
    }

    for name, dataframe in [
        ("random_portfolios", random_portfolios),
        ("efficient_portfolios", efficient_portfolios),
        ("exact_frontier", exact_frontier),
    ]:
        missing_columns = required_columns - set(dataframe.columns)

        if missing_columns:
            raise ValueError(
                f"{name} is missing required columns: "
                f"{missing_columns}"
            )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        random_portfolios["Annualized Volatility"],
        random_portfolios["Annualized Return"],
        alpha=0.25,
        label="Random Portfolios",
    )

    ax.scatter(
        efficient_portfolios["Annualized Volatility"],
        efficient_portfolios["Annualized Return"],
        label="Approximate Efficient Frontier",
    )

    ax.plot(
        exact_frontier["Annualized Volatility"],
        exact_frontier["Annualized Return"],
        linewidth=2,
        label="Exact Efficient Frontier",
    )

    ax.set_xlabel("Annualized Volatility")
    ax.set_ylabel("Annualized Return")
    ax.set_title("Approximate vs Exact Efficient Frontier")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()

    # Create the output directory if it does not exist.
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output_file, dpi=300)

    if show:
        plt.show()

    plt.close(fig)


def plot_cumulative_returns(
    cumulative_returns: pd.DataFrame,
    output_path: str = "outputs/figures/cumulative_returns.png",
    show: bool = True,
) -> None:
    """
    Plot the cumulative returns of the selected assets.
    """

    if cumulative_returns.empty:
        raise ValueError("cumulative_returns cannot be empty.")

    fig, ax = plt.subplots(figsize=(10, 6))

    cumulative_returns.plot(ax=ax, linewidth=1.5)

    ax.set_title("Cumulative Returns of Selected Assets")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.legend(title="Asset")
    ax.grid(True)

    fig.tight_layout()

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output_file, dpi=300)

    if show:
        plt.show()

    plt.close(fig)

def plot_correlation_heatmap(
    correlation_matrix: pd.DataFrame,
    output_path: str = "outputs/figures/correlation_heatmap.png",
    show: bool = True,
) -> None:
    """
    Plot the correlation matrix as a heatmap.
    """

    if correlation_matrix.empty:
        raise ValueError("correlation_matrix cannot be empty.")

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(
        correlation_matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )

    ax.set_xticks(range(len(correlation_matrix.columns)))
    ax.set_yticks(range(len(correlation_matrix.index)))

    ax.set_xticklabels(correlation_matrix.columns)
    ax.set_yticklabels(correlation_matrix.index)

    for row in range(len(correlation_matrix.index)):
        for column in range(len(correlation_matrix.columns)):
            value = correlation_matrix.iloc[row, column]

            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
            )

    ax.set_title("Asset Correlation Matrix")
    fig.colorbar(image, ax=ax, label="Correlation")

    fig.tight_layout()

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output_file, dpi=300)

    if show:
        plt.show()

    plt.close(fig)

def plot_portfolio_weights(
    weights: pd.DataFrame,
    output_path: str = "outputs/figures/portfolio_weights.png",
    show: bool = True,
) -> None:
    """
    Plot portfolio asset allocations as a stacked bar chart.

    Each row represents a portfolio and each column represents an asset.
    """

    if weights.empty:
        raise ValueError("weights cannot be empty.")

    fig, ax = plt.subplots(figsize=(10, 6))

    weights.plot(
        kind="bar",
        stacked=True,
        ax=ax,
    )

    ax.set_title("Asset Allocation Across Portfolios")
    ax.set_xlabel("Portfolio")
    ax.set_ylabel("Portfolio Weight")
    ax.legend(title="Asset", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output_file, dpi=300)

    if show:
        plt.show()

    plt.close(fig)

