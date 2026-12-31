# Agentic Supply Chain Optimizer

A multi-agent system that forecasts demand, then recommends store-to-store transfers and supplier orders within a budget.

## Agents

| Agent | Code | Role |
|---|---|---|
| Orchestrator | `src/agents/orchestrator_agent.py` | Coordinates the other agents and caches their results |
| Historical demand | `src/historical/historical_agent.py` | Summarises past sales over several time windows |
| Forecasting | `src/forecasting/forecasting_agent.py` | Predicts demand with a LightGBM model |
| Stock transfer | `src/inventory/inventory_agent.py` | Recommends transfers and orders |
| Budget | `src/optimization/budget_agent.py` | Fits the recommended orders to the supplier budget |

`app.py` is the Dash interface.

## Data

The sales, product, inventory and budget files are not included, and neither is the trained model. Store codes and regions in the code are anonymised. The app does not start without these files.
