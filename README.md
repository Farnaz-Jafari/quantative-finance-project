# Quantitative Portfolio Analysis and Optimization

A Python-based project focused on quantitative financial analysis, portfolio optimization, efficient frontier construction, and historical portfolio performance evaluation.

The project investigates the relationship between risk and return across different asset classes, implements several portfolio optimization strategies, and evaluates their performance using in-sample, out-of-sample, and walk-forward analysis.

## Project Overview

This project analyzes a portfolio consisting of three exchange-traded funds (ETFs):

- **SPY** – SPDR S&P 500 ETF Trust (U.S. equities)
- **TLT** – iShares 20+ Year Treasury Bond ETF (long-term U.S. Treasury bonds)
- **GLD** – SPDR Gold Shares (gold)

Historical market data is collected from Yahoo Finance using the `yfinance` Python library.

The analysis covers January 2020 through December 2025.

## Key Features

### 1. Market Data Collection
- Download historical adjusted market prices using `yfinance`.
- Handle MultiIndex and single-level price columns.
- Sort observations chronologically and handle missing values.
- Calculate daily and cumulative returns.

### 2. Risk and Return Analysis
- Calculate mean daily returns and daily volatility.
- Calculate annualized arithmetic mean returns and annualized volatility.
- Construct covariance matrices.
- Analyze correlations between assets.

### 3. Portfolio Optimization

Implement four portfolio strategies:

- Minimum Variance Portfolio
- Maximum Return Portfolio
- Maximum Sharpe Ratio Portfolio
- Equal-Weight Portfolio (benchmark)

Portfolio optimization uses SciPy's Sequential Least Squares Programming (SLSQP) algorithm, subject to long-only constraints and a fully invested portfolio.

### 4. Efficient Frontier Construction
- Generate 1,000 random long-only portfolios using a Dirichlet distribution.
- Identify approximately efficient portfolios using Pareto dominance.
- Construct an exact efficient frontier by minimizing portfolio variance across 50 target-return levels.

### 5. Portfolio Performance Evaluation
- Compare portfolio strategies using annualized return, annualized volatility, and Sharpe ratio.
- Perform in-sample and out-of-sample evaluation.
- Conduct expanding-window walk-forward evaluation across 2023, 2024, and 2025.
- Analyze portfolio weight stability across evaluation periods.

The in-sample/out-of-sample comparison and walk-forward evaluation include Minimum Variance, Maximum Sharpe, and Equal-Weight portfolios.

### 6. Visualization and Reporting

The project generates four visualizations:

- Cumulative returns
- Asset correlation heatmap
- Portfolio allocation weights
- Approximate and exact efficient frontiers

It also exports 12 CSV analysis tables and a consolidated Markdown report.

## Selected Visualizations

### Efficient Frontier

![Approximate and exact efficient frontier](outputs/figures/exact_efficient_frontier.png)

### Cumulative Returns

![Cumulative returns of selected assets](outputs/figures/cumulative_returns.png)

### Asset Correlation

![Asset correlation heatmap](outputs/figures/correlation_heatmap.png)

### Portfolio Allocations

![Portfolio allocation weights](outputs/figures/portfolio_weights.png)

## Methodology and Assumptions

The analysis uses the following assumptions:

- Adjusted closing prices are used to calculate daily returns.
- Annualization uses 252 trading days.
- The assumed annual risk-free rate is 3%.
- Portfolio weights are constrained between 0 and 1.
- Portfolio weights must sum to 1.
- Short selling is not permitted.
- Random portfolio generation uses a fixed random seed for reproducibility.

Annualized arithmetic mean return is calculated as:

`Mean Daily Return × 252`

Annualized volatility is calculated as:

`Daily Volatility × √252`

The Sharpe ratio is calculated using the assumed annual risk-free rate of 3%.

### Evaluation Periods

**In-sample / Out-of-sample evaluation:**
- Training period: 2020–2024
- Testing period: 2025

**Walk-forward evaluation:**
- Train through 2022 → Test 2023
- Train through 2023 → Test 2024
- Train through 2024 → Test 2025

The training window expands after each evaluation period. Testing data is not used to estimate portfolio weights.

## Selected Results

The following results were obtained from the historical analysis.

### Asset-Level Performance

| Asset | Annualized Mean Return | Annualized Volatility |
|---|---:|---:|
| GLD | 18.28% | 16.34% |
| SPY | 16.02% | 20.75% |
| TLT | -3.24% | 17.11% |

### Out-of-Sample Performance (2025)

| Portfolio | Annualized Mean Return | Annualized Volatility | Sharpe Ratio |
|---|---:|---:|---:|
| Minimum Variance | 25.11% | 10.38% | 2.13 |
| Maximum Sharpe | 36.67% | 14.19% | 2.37 |
| Equal Weight | 24.97% | 10.55% | 2.08 |

These results represent historical performance over the selected periods and should not be interpreted as predictions of future performance.

## Project Structure

```text
quantative-finance-project/
│
├── outputs/
│   ├── figures/
│   │   ├── correlation_heatmap.png
│   │   ├── cumulative_returns.png
│   │   ├── exact_efficient_frontier.png
│   │   └── portfolio_weights.png
│   │
│   ├── tables/
│   │   ├── approximate_efficient_portfolios.csv
│   │   ├── asset_metrics.csv
│   │   ├── correlation_matrix.csv
│   │   ├── exact_efficient_frontier.csv
│   │   ├── full_sample_portfolio_metrics.csv
│   │   ├── in_sample_out_of_sample_comparison.csv
│   │   ├── in_sample_training_weights.csv
│   │   ├── portfolio_weights.csv
│   │   ├── random_portfolios_performance.csv
│   │   ├── walk_forward_results.csv
│   │   ├── walk_forward_weights.csv
│   │   └── weight_stability.csv
│   │
│   └── analysis_report.md
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_collection.py
│   ├── portfolio_evaluation.py
│   ├── portfolio_metrics.py
│   ├── portfolio_optimization.py
│   ├── reporting.py
│   ├── returns.py
│   ├── risk_analysis.py
│   └── visualization.py
│
├── tests/
│   ├── __init__.py
│   ├── test_data_collection.py
│   ├── test_portfolio_evaluation.py
│   ├── test_portfolio_metrics.py
│   ├── test_portfolio_optimization.py
│   ├── test_returns.py
│   └── test_risk_analysis.py
│
├── run_analysis.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### Requirements

- Python 3.10 or later
- Internet connection for downloading market data

### Clone the Repository

```bash
git clone https://github.com/Farnaz-Jafari/quantative-finance-project.git
cd quantative-finance-project
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Analysis

Run the main analysis script from the project root:

```bash
python run_analysis.py
```

The script automatically:

1. Downloads historical market data.
2. Calculates daily and cumulative returns.
3. Analyzes asset-level risk and return.
4. Optimizes portfolio allocations.
5. Generates approximate and exact efficient frontiers.
6. Evaluates portfolio performance.
7. Produces visualizations.
8. Exports CSV tables and a Markdown report.

Generated files are saved in the `outputs/` directory.

To modify the assets, date range, or financial assumptions, edit `src/config.py`.

## Running Tests

Run the automated test suite from the project root:

```bash
python -m pytest -v
```

The project includes 32 automated tests covering data collection, return calculations, risk and return metrics, portfolio optimization, and portfolio evaluation.

## Limitations

This project is intended for educational and research purposes.

The analysis is based on historical market data and simplified portfolio assumptions. Portfolio returns are calculated using fixed target weights applied to daily asset returns, without explicitly modeling the costs of rebalancing.

The following factors are not modeled:

- Transaction costs and commissions
- Taxes and slippage
- Liquidity constraints and market impact
- Dynamic risk-free rates

Historical performance does not guarantee future results.

## Technologies

- Python
- NumPy
- Pandas
- SciPy
- Matplotlib
- yfinance
- Tabulate
- Pytest

---

**Author:** Farnaz Jafari

**Areas of Interest:** Quantitative Finance, Financial Data Analysis, and Portfolio Optimization