"""
Main execution script for quantitative portfolio analysis.

This script coordinates data collection, portfolio analysis,
optimization, evaluation, visualization, and reporting.
"""

import numpy as np
import pandas as pd

from src.config import (
    TICKERS,
    START_DATE,
    END_DATE,
    TRADING_DAYS,
    RISK_FREE_RATE,
)

from src.data_collection import download_market_data
from src.returns import (
    calculate_daily_returns,
    calculate_cumulative_returns,
)
from src.risk_analysis import calculate_risk_return_metrics

from src.portfolio_metrics import (
    calculate_portfolio_metrics,
    calculate_sharpe_ratio,
    calculate_covariance_matrix,
    calculate_mean_returns,
    calculate_portfolio_daily_volatility,
    calculate_annualized_portfolio_volatility,
)

from src.portfolio_optimization import (
    calculate_portfolios_performance,
    identify_efficient_portfolios,
    generate_random_portfolios,
    optimize_minimum_variance_portfolio,
    optimize_minimum_variance_for_target_return,
    optimize_maximum_return_portfolio,
    optimize_maximum_sharpe_portfolio,
)

from src.portfolio_evaluation import (
    evaluate_in_sample_out_of_sample,
    run_walk_forward_evaluation,
    analyze_weight_stability,
)

from src.visualization import (
    plot_efficient_frontier,
    plot_cumulative_returns,
    plot_correlation_heatmap,
    plot_portfolio_weights,
)

from src.reporting import (
    save_tables,
    save_markdown_report,
)

def main():
    # ============================================================
    # 1. Download Market Data
    # ============================================================

    print("\n" + "=" * 60)
    print("1. Downloading Market Data")
    print("=" * 60)

    prices = download_market_data(
        tickers=TICKERS,
        start_date=START_DATE,
        end_date=END_DATE,
    )

    print("\nDownloaded Market Data:")
    print(prices.head())
    print(f"\nData shape: {prices.shape}")
    print(f"Date range: {prices.index.min()} to {prices.index.max()}")


    # ============================================================
    # 2. Calculate Daily and Cumulative Returns
    # ============================================================

    print("\n" + "=" * 60)
    print("2. Calculating Returns")
    print("=" * 60)

    daily_returns = calculate_daily_returns(prices)
    cumulative_returns = calculate_cumulative_returns(daily_returns)

    print("\nDaily Returns:")
    print(daily_returns.head())

    print("\nCumulative Returns:")
    print(cumulative_returns.tail())


    # ============================================================
    # 3. Asset-Level Risk and Return Analysis
    # ============================================================

    print("\n" + "=" * 60)
    print("3. Asset Risk and Return Analysis")
    print("=" * 60)

    asset_metrics = calculate_risk_return_metrics(
        returns=daily_returns,
        trading_days=TRADING_DAYS,
    )

    correlation_matrix = daily_returns.corr()

    print("\nAnnualized Asset Metrics:")
    print(asset_metrics)

    print("\nAsset Correlation Matrix:")
    print(correlation_matrix)


    # ============================================================
    # 4. Full-Sample Portfolio Optimization
    # ============================================================

    print("\n" + "=" * 60)
    print("4. Full-Sample Portfolio Optimization")
    print("=" * 60)

    covariance_matrix = calculate_covariance_matrix(daily_returns)
    mean_returns = calculate_mean_returns(daily_returns)

    # Optimize portfolio weights.
    minimum_variance_weights = optimize_minimum_variance_portfolio(
        daily_returns
    )

    maximum_return_weights = optimize_maximum_return_portfolio(
        daily_returns,
        trading_days=TRADING_DAYS,
    )

    maximum_sharpe_weights = optimize_maximum_sharpe_portfolio(
        daily_returns,
        trading_days=TRADING_DAYS,
        risk_free_rate=RISK_FREE_RATE,
    )

    # Create an equal-weight benchmark portfolio.
    equal_weights = pd.Series(
        1 / len(daily_returns.columns),
        index=daily_returns.columns,
    )

    # Convert optimized portfolio weights into dictionaries.
    portfolio_weights = {
        "Minimum Variance": minimum_variance_weights.to_dict(),
        "Maximum Return": maximum_return_weights.to_dict(),
        "Maximum Sharpe": maximum_sharpe_weights.to_dict(),
        "Equal Weight": equal_weights.to_dict(),
    }

    # Calculate portfolio weights table.
    portfolio_weights_table = pd.DataFrame(portfolio_weights).T

    print("\nOptimized Portfolio Weights:")
    print(portfolio_weights_table)

    # Calculate performance metrics for each portfolio.
    portfolio_metrics_list = []

    for portfolio_name, weights in portfolio_weights.items():

        metrics = calculate_portfolio_metrics(
            returns=daily_returns,
            weights=weights,
            trading_days=TRADING_DAYS,
        )

        sharpe_ratio = calculate_sharpe_ratio(
            annualized_mean_return=metrics["Annualized Mean Return"],
            annualized_volatility=metrics["Annualized Volatility"],
            risk_free_rate=RISK_FREE_RATE,
        )

        metrics["Sharpe Ratio"] = sharpe_ratio
        metrics.name = portfolio_name

        portfolio_metrics_list.append(metrics)

    full_sample_portfolio_metrics = pd.DataFrame(
        portfolio_metrics_list
    )

    print("\nFull-Sample Portfolio Performance:")
    print(full_sample_portfolio_metrics)


    # ============================================================
    # 5. Approximate Efficient Frontier
    # ============================================================

    print("\n" + "=" * 60)
    print("5. Approximate Efficient Frontier")
    print("=" * 60)

    random_weights = generate_random_portfolios(
        number_of_portfolios=1000,
        number_of_assets=len(daily_returns.columns),
    )

    random_portfolios_performance = calculate_portfolios_performance(
        weights=random_weights,
        mean_returns=mean_returns,
        cov_matrix=covariance_matrix,
        trading_days=TRADING_DAYS,
        risk_free_rate=RISK_FREE_RATE,
    )

    efficient_portfolios = identify_efficient_portfolios(
        random_portfolios_performance
    )

    print(
        f"\nNumber of random portfolios: "
        f"{len(random_portfolios_performance)}"
    )

    print(
        f"Number of approximately efficient portfolios: "
        f"{len(efficient_portfolios)}"
    )


    # ============================================================
    # 6. Exact Efficient Frontier
    # ============================================================

    print("\n" + "=" * 60)
    print("6. Exact Efficient Frontier")
    print("=" * 60)

    minimum_variance_metrics = calculate_portfolio_metrics(
        returns=daily_returns,
        weights=portfolio_weights["Minimum Variance"],
        trading_days=TRADING_DAYS,
    )

    minimum_target_return = minimum_variance_metrics[
        "Annualized Mean Return"
    ]

    maximum_target_return = mean_returns.max() * TRADING_DAYS

    target_returns = np.linspace(
        minimum_target_return,
        maximum_target_return,
        50,
    )

    exact_frontier_results = []

    for target_return in target_returns:

        optimized_weights = optimize_minimum_variance_for_target_return(
            mean_returns=mean_returns,
            cov_matrix=covariance_matrix,
            target_return=target_return,
            trading_days=TRADING_DAYS,
        )

        daily_volatility = calculate_portfolio_daily_volatility(
            covariance_matrix,
            optimized_weights,
        )   

        annualized_volatility = calculate_annualized_portfolio_volatility(
            daily_volatility,
            trading_days=TRADING_DAYS,
        )

        exact_frontier_results.append({
            "Annualized Return": target_return,
            "Annualized Volatility": annualized_volatility,
        })

    exact_frontier = pd.DataFrame(exact_frontier_results)

    print("\nExact Efficient Frontier:")
    print(exact_frontier.head())


    # ============================================================
    # 7. Visualize Results
    # ============================================================

    print("\n" + "=" * 60)
    print("7. Visualizing Results")
    print("=" * 60)

    plot_efficient_frontier(
        random_portfolios=random_portfolios_performance,
        efficient_portfolios=efficient_portfolios,
        exact_frontier=exact_frontier,
    )

    plot_cumulative_returns(
        cumulative_returns=cumulative_returns,
    )

    plot_correlation_heatmap(
        correlation_matrix=correlation_matrix,
    )

    plot_portfolio_weights(
        weights=portfolio_weights_table,
    )


    # ============================================================
    # 8. In-Sample and Out-of-Sample Evaluation
    # ============================================================

    print("\n" + "=" * 60)
    print("8. In-Sample and Out-of-Sample Evaluation")
    print("=" * 60)

    in_sample_comparison, training_weights = evaluate_in_sample_out_of_sample(
        daily_returns=daily_returns,
        train_start="2020-01-01",
        train_end="2024-12-31",
        test_start="2025-01-01",
        test_end="2025-12-31",
        trading_days=TRADING_DAYS,
        risk_free_rate=RISK_FREE_RATE,
    )

    print("\nIn-Sample / Out-of-Sample Performance:")
    print(in_sample_comparison)

    print("\nTraining Portfolio Weights:")
    print(training_weights)


    # ============================================================
    # 9. Walk-Forward Evaluation
    # ============================================================

    print("\n" + "=" * 60)
    print("9. Walk-Forward Evaluation")
    print("=" * 60)

    evaluation_periods = [
        {"train_end": "2022-12-31", "test_year": 2023},
        {"train_end": "2023-12-31", "test_year": 2024},
        {"train_end": "2024-12-31", "test_year": 2025},
    ]

    walk_forward_results, walk_forward_weights = run_walk_forward_evaluation(
        daily_returns=daily_returns,
        evaluation_periods=evaluation_periods,
        trading_days=TRADING_DAYS,
        risk_free_rate=RISK_FREE_RATE,
    )

    print("\nWalk-Forward Performance:")
    print(walk_forward_results)

    print("\nWalk-Forward Portfolio Weights:")
    print(walk_forward_weights)

    weight_stability = analyze_weight_stability(
        walk_forward_weights
    )

    print("\nPortfolio Weight Stability:")
    print(weight_stability)


    # ============================================================
    # 10. Export Tables and Generate Report
    # ============================================================

    print("\n" + "=" * 60)
    print("10. Saving Analysis Results")
    print("=" * 60)

    analysis_tables = {
        "asset_metrics": asset_metrics,
        "correlation_matrix": correlation_matrix,
        "full_sample_portfolio_metrics": full_sample_portfolio_metrics,
        "portfolio_weights": portfolio_weights_table,
        "random_portfolios_performance": random_portfolios_performance,
        "approximate_efficient_portfolios": efficient_portfolios,
        "exact_efficient_frontier": exact_frontier,
        "in_sample_out_of_sample_comparison": in_sample_comparison,
        "in_sample_training_weights": training_weights,
        "walk_forward_results": walk_forward_results,
        "walk_forward_weights": walk_forward_weights,
        "weight_stability": weight_stability,
    }

    save_tables(analysis_tables)

    save_markdown_report(analysis_tables)

    print("\n" + "=" * 60)
    print("Analysis Completed Successfully")
    print("=" * 60)


if __name__ == "__main__":
    main()