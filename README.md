# Agentic Supply Chain Optimizer

<img src="docs/assets/banner.svg" alt="Agentic Supply Chain Optimizer: demand forecasts, stock transfers and orders that fit the budget" width="100%">

A multi-agent system for retail stock. It forecasts demand per store, covers shortages with transfers where it can, and orders the rest within the supplier's budget.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img src="docs/assets/architecture-light.svg" alt="Sales data feeds the forecast, then transfers, then the budget, then the dashboard" width="100%">
</picture>

An orchestrator runs the agents in order and caches their results. Each shortage is covered in this order:

1. Stores with excess stock in the same region
2. The central depot
3. A new supplier order

If the orders cost more than the budget, every quantity is reduced by the same ratio.

| Agent | Code | Role |
|---|---|---|
| Orchestrator | `src/agents/orchestrator_agent.py` | Runs the other agents and caches their results |
| Historical demand | `src/historical/historical_agent.py` | Summarises past sales over several time windows |
| Forecasting | `src/forecasting/forecasting_agent.py` | Predicts demand with LightGBM |
| Stock transfer | `src/inventory/inventory_agent.py` | Recommends transfers and orders |
| Budget | `src/optimization/budget_agent.py` | Fits the orders to the supplier budget |

The agents follow explicit rules and a trained forecasting model. They do not use an LLM.

## Forecasting model

- LightGBM regressor with a Poisson objective, suited to count data
- Features for lags, rolling demand, price trend, seasonality and sales events
- Split by date: the last 45 days for testing and the 45 days before for validation
- RMSE of 0.2086 on the original private sales data, which can't be reproduced from this repository

## Data

The sales, product, inventory and budget files and the trained model are not included. Store codes and regions are anonymised. `app.py` needs those files in `data_files/` and `src/models/`, so it does not start without them.

## Built with

Python, LightGBM, Polars, pandas, scikit-learn, Dash and Plotly.
