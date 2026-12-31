from .base_agent import BaseAgent

from src.forecasting.forecasting_agent import ForecastingAgent
from src.forecasting.feature_builder import FeatureBuilder
from src.inventory.inventory_agent import StockTransferAgent
from src.historical.historical_agent import HistoricalDemandAgent

from src.optimization.budget_preprocessing import BudgetPreprocessing
from src.optimization.budget_agent import BudgetAgent

import pandas as pd
from datetime import date


class OrchestratorAgent(BaseAgent):

    def __init__(self, data_service):
        super().__init__()
        self.data_service = data_service

        self._forecast_cache = {}
        self._historical_cache = {}
        self._transfer_cache = {}

    # =================================================
    # PERCEIVE
    # =================================================
    def perceive(self, input_data):
        self.state.update(input_data)

    # =================================================
    # HISTORICAL
    # =================================================
    def _run_historical(self):

        supplier_id = self.state["supplier_id"]
        brand = self.state.get("brand")
        ref_date = pd.to_datetime(self.state.get("start_date"))

        cache_key = (supplier_id, str(brand), ref_date.strftime("%Y-%m-%d"))

        if cache_key in self._historical_cache:
            return self._historical_cache[cache_key]

        agent = HistoricalDemandAgent()

        agent.perceive({
            "store_id": None,
            "supplier_id": supplier_id,
            "brand": brand,
            "reference_date": ref_date,
            "sales_df": self.data_service.get_sales(),
            "products_df": self.data_service.get_products(),
            "periods": [3, 7, 15, 30, 60, 90, 120, 150, 210]
        })

        agent.decide()
        hist_df = agent.act()

        self._historical_cache[cache_key] = hist_df
        return hist_df

    # =================================================
    # FORECAST
    # =================================================
    def _run_forecast(self):

        supplier_id = str(self.state["supplier_id"])
        brand = self.state.get("brand")
        start_date = pd.to_datetime(self.state.get("start_date", date.today()))
        horizon = int(self.state.get("horizon", 30))

        cache_key = (supplier_id, str(brand), start_date, horizon)

        if cache_key in self._forecast_cache:
            return self._forecast_cache[cache_key]

        sales_df = self.data_service.get_relevant_sales(supplier_id).copy()
        products_df = self.data_service.get_products()

        sales_df = self._filter_active_products(
            sales_df, products_df, supplier_id, start_date, 180
        )

        forecast_agent = ForecastingAgent(
            "src/models/lightgbm_model_production.pkl",
            FeatureBuilder()
        )

        forecast_df = self._build_global_forecast(
            forecast_agent,
            sales_df,
            products_df,
            supplier_id,
            start_date,
            horizon,
            brand
        )

        historical_df = self._run_historical()

        if not historical_df.empty:
            forecast_df = forecast_df.merge(
                historical_df,
                on=["store_id", "product_id"],
                how="left"
            )

        self._forecast_cache[cache_key] = forecast_df
        return forecast_df

    # =================================================
    # ACTIVE PRODUCT FILTER
    # =================================================
    def _filter_active_products(
        self,
        sales_df,
        products_df,
        supplier_id,
        start_date,
        window_days
    ):

        supplier_products = set(
            products_df.loc[
                products_df["supplier_id"].astype(str) == str(supplier_id),
                "product_id"
            ].astype(str)
        )

        sales_df = sales_df[
            sales_df["product_id"].astype(str).isin(supplier_products)
        ].copy()

        if sales_df.empty:
            return sales_df

        sales_df["date_of_transaction"] = pd.to_datetime(
            sales_df["date_of_transaction"],
            errors="coerce"
        )

        last_sales = sales_df.groupby("product_id")["date_of_transaction"].max()
        days_since = (start_date - last_sales).dt.days

        active = set(last_sales[days_since <= window_days].index)
        historical = set(last_sales.index)
        new = supplier_products - historical

        return sales_df[
            sales_df["product_id"].isin(active.union(new))
        ]

    # =================================================
    # GLOBAL FORECAST BUILDER
    # =================================================
    def _build_global_forecast(
        self,
        forecasting_agent,
        sales_df,
        products_df,
        supplier_id,
        start_date,
        horizon,
        brand=None
    ):

        results = []

        for store in sales_df["store_id"].dropna().unique():
            try:
                results.append(
                    forecasting_agent.run({
                        "store_id": store,
                        "supplier_id": supplier_id,
                        "brand": brand,
                        "sales_df": sales_df,
                        "products_df": products_df,
                        "horizon": horizon,
                        "start_date": start_date
                    })
                )
            except Exception as e:
                print(f"[FORECAST SKIP] store={store}: {e}")

        if not results:
            return pd.DataFrame()

        return pd.concat(results, ignore_index=True)

    # =================================================
    # TRANSFER ENGINE
    # =================================================
    def _run_transfer(self, forecast_df):
        supplier_id = self.state["supplier_id"]
        brand = self.state.get("brand")
        start_date = pd.to_datetime(self.state.get("start_date", date.today()))
        horizon = int(self.state.get("horizon", 30))
        cache_key = (str(supplier_id), str(brand), start_date, horizon)

        if cache_key in self._transfer_cache:
            return self._transfer_cache[cache_key]

        historical_df = self._run_historical()

        agent = StockTransferAgent(supplier_id)

        output = agent.run({
            "forecast_df": forecast_df,
            "historical_df": historical_df,
            "sales_processed": self.data_service.get_sales(),
            "inventory_df": self.data_service.get_inventory()
        })

        # -------------------------------------------------
        # FIX: normalize return type
        # -------------------------------------------------
        decisions = []
        if isinstance(output, dict):
            decisions = output.get("decisions", [])
        elif isinstance(output, list):
            decisions = output

        self._transfer_cache[cache_key] = decisions
        return decisions

    # =================================================
    # BUDGET ENGINE
    # =================================================
    def _run_budget(self, decisions, coverage_df):

        supplier_id = self.state["supplier_id"]
        brand = self.state.get("brand")
        start_date = pd.to_datetime(self.state.get("start_date", date.today()))
        horizon = int(self.state.get("horizon", 30))
        cache_key = (str(supplier_id), str(brand), start_date, horizon)

        if not hasattr(self, "_budget_cache"):
            self._budget_cache = {}

        if cache_key in self._budget_cache:
            return self._budget_cache[cache_key]

        preprocessing = BudgetPreprocessing()

        orders_df = preprocessing.run(
            decisions=decisions,
            coverage_df=coverage_df,
            preprocessed_sales=self.data_service.get_sales()
        )

        if orders_df.empty:
            return {"orders": pd.DataFrame(), "summary": {}}

        budget_agent = BudgetAgent()

        budget_agent.perceive({
            "orders_df": orders_df,
            "supplier_budget_df": self.data_service.suppliers,
            "supplier_id": self.state["supplier_id"],
            "brand": self.state.get("brand")
        })

        budget_agent.decide()

        result = budget_agent.act()
        self._budget_cache[cache_key] = result
        return result

    # =================================================
    # DECIDE
    # =================================================
    def decide(self, budget_only=False):

        store_id = self.state["store_id"]

        forecast_df = self._run_forecast()
        historical_df = self._run_historical()

        transfer_output = self._run_transfer(forecast_df)
        decisions_all = transfer_output  # already list

        store_decisions = [
            d for d in decisions_all if d.get("store_id") == store_id
        ]

        # IMPORTANT FIX:
        # 1. If budget_only is True (from Budget button), we don't filter by store_id
        #    so we show all stores.
        # 2. If store_id is NOT in the state or is None, we also show all stores.
        
        if budget_only or not store_id:
            budget_decisions = decisions_all
        else:
            budget_decisions = [
                d for d in decisions_all if d.get("store_id") == store_id
            ]

        budget_result = self._run_budget(
            budget_decisions,
            forecast_df
        )

        store_forecast = (
            forecast_df[forecast_df["store_id"] == store_id].copy()
            if not forecast_df.empty else pd.DataFrame()
        )

        store_historical = (
            historical_df[historical_df["store_id"] == store_id].copy()
            if not historical_df.empty else pd.DataFrame()
        )

        self.state.update({
            "forecast_df": forecast_df,
            "historical_df": historical_df,
            "store_forecast": store_forecast,
            "store_historical": store_historical,
            "decisions": store_decisions,
            "budget_orders": budget_result.get("orders", pd.DataFrame()),
            "budget_summary": budget_result.get("summary", {})
        })

        return {
            "forecast_df": forecast_df,
            "historical_df": historical_df,
            "store_forecast": store_forecast,
            "store_historical": store_historical,
            "decisions": store_decisions,
            "budget_orders": budget_result.get("orders", pd.DataFrame()),
            "budget_summary": budget_result.get("summary", {})
        }

    # =================================================
    # ACT
    # =================================================
    def act(self):
        return {
            "decisions": self.state.get("decisions", []),
            "budget_orders": self.state.get("budget_orders", pd.DataFrame()),
            "budget_summary": self.state.get("budget_summary", {})
        }