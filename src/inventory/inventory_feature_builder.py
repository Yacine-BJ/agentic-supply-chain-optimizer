import pandas as pd
import numpy as np


class Inventory_Feature_Builder:

    MIN_DAILY_AVG = 0.01
    BUFFER_RATIO = 0.15
    MIN_ACTION_QTY = 2

    SLOW_MOVER_THRESHOLD = 0.02
    VERY_SLOW_THRESHOLD = 0.005

    HISTORY_HORIZON_DAYS = 210  # IMPORTANT for your requirement

    # =========================================================
    # MAIN PIPELINE
    # =========================================================
    def run(
        self,
        forecast_df: pd.DataFrame,
        sales_df: pd.DataFrame,
        inventory_df: pd.DataFrame,
        supplier_id: str,
        historical_df: pd.DataFrame = None
    ):

        forecast_df = self._normalize(forecast_df)
        sales_df = self._normalize(sales_df)
        inventory_df = self._normalize(inventory_df)

        supplier_id = str(supplier_id)

        avg_sales = self._compute_average_daily_sales(sales_df)

        coverage = self._compute_coverage(inventory_df, avg_sales)

        coverage = self._classify_velocity(coverage)

        coverage = self.merge_coverage_forecasts(
            coverage,
            forecast_df
        )

        # =====================================================
        # NEW: HISTORICAL + FORECAST ENVELOPE (CORE FIX)
        # =====================================================
        if historical_df is not None and not historical_df.empty:
            coverage = self._merge_historical(coverage, historical_df)

        coverage = coverage[coverage["supplier_id"] == supplier_id].copy()

        coverage = self._apply_thresholds(coverage)

        coverage = self._compute_quantities(coverage)

        return coverage

    # =========================================================
    # NORMALIZATION
    # =========================================================
    def _normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()

        df = df.copy()

        for col in ["store_id", "product_id", "supplier_id"]:
            if col in df.columns:
                df[col] = df[col].astype(str)

        if "date_of_transaction" in df.columns:
            df["date_of_transaction"] = pd.to_datetime(
                df["date_of_transaction"],
                errors="coerce"
            )

        return df

    # =========================================================
    # AVERAGE DAILY SALES
    # =========================================================
    def _compute_average_daily_sales(self, sales_df: pd.DataFrame) -> pd.DataFrame:

        if sales_df.empty:
            return pd.DataFrame(columns=["store_id", "product_id", "daily_avg"])

        records = []

        today = pd.Timestamp.today()

        for (store, product), group in sales_df.groupby(["store_id", "product_id"]):

            first_sale = group["date_of_transaction"].min()
            total_qty = group["quantity"].sum()

            days = max((today - first_sale).days, 1)

            records.append({
                "store_id": store,
                "product_id": product,
                "daily_avg": total_qty / days
            })

        return pd.DataFrame(records)

    # =========================================================
    # INVENTORY COVERAGE
    # =========================================================
    def _compute_coverage(self, inventory_df, avg_sales_df):

        df = inventory_df.merge(
            avg_sales_df,
            on=["store_id", "product_id"],
            how="left"
        )

        df["stock"] = pd.to_numeric(df["stock"], errors="coerce").fillna(0)
        df["daily_avg"] = pd.to_numeric(df["daily_avg"], errors="coerce").fillna(0)

        df["daily_avg_adjusted"] = np.maximum(df["daily_avg"], self.MIN_DAILY_AVG)

        df["coverage_days"] = df["stock"] / df["daily_avg_adjusted"]

        return df

    # =========================================================
    # VELOCITY
    # =========================================================
    def _classify_velocity(self, df):

        df["velocity"] = np.select(
            [
                df["daily_avg"] > 0.1,
                df["daily_avg"] > self.SLOW_MOVER_THRESHOLD,
                df["daily_avg"] > self.VERY_SLOW_THRESHOLD
            ],
            ["fast", "medium", "slow"],
            default="very_slow"
        )

        return df

    # =========================================================
    # FORECAST MERGE
    # =========================================================
    def merge_coverage_forecasts(self, coverage_df, forecasts_df):

        if forecasts_df is None or forecasts_df.empty:
            coverage_df["total_predicted_quantity"] = 0
            coverage_df["forecast_qty"] = 0
            return coverage_df

        df = coverage_df.merge(
            forecasts_df[
                ["store_id", "product_id", "supplier_id", "total_predicted_quantity"]
            ],
            on=["store_id", "product_id", "supplier_id"],
            how="left"
        )

        df["total_predicted_quantity"] = df["total_predicted_quantity"].fillna(0)

        df["forecast_qty"] = df["total_predicted_quantity"]

        return df

    # =========================================================
    # NEW: HISTORICAL MERGE (210 DAYS LOGIC)
    # =========================================================
    def _merge_historical(self, coverage, historical_df):

        hist_cols = [c for c in historical_df.columns if "qty_last_" in c]

        hist = historical_df[["store_id", "product_id"] + hist_cols].copy()

        df = coverage.merge(
            hist,
            on=["store_id", "product_id"],
            how="left"
        )

        df[hist_cols] = df[hist_cols].fillna(0)

        # MAX HISTORICAL DEMAND (your requirement)
        df["historical_max_210d"] = df[hist_cols].max(axis=1)

        return df

    # =========================================================
    # THRESHOLDS
    # =========================================================
    def _apply_thresholds(self, df):

        df["min_threshold"] = df.apply(self._get_min_threshold, axis=1)
        df["max_threshold"] = df["min_threshold"] * (1 + self.BUFFER_RATIO)

        df["status"] = np.select(
            [
                df["coverage_days"] < df["min_threshold"],
                df["coverage_days"] > df["max_threshold"]
            ],
            ["shortage", "surplus"],
            default="normal"
        )

        return df

    def _get_min_threshold(self, row):

        if row["division"] in ["SC", "HC", "AC", "BC"]:
            return 210 if row["quality"] == "SELECTIF" else 150
        if row["division"] == "FG":
            return 120
        if row["division"] == "MP":
            return 180 if row["quality"] == "SELECTIF" else 120

        return 120

    # =========================================================
    # QUANTITY ENGINE (CORE FIX: 210D MAX RULE)
    # =========================================================
    def _compute_quantities(self, df):

        # =====================================================
        # CORE RULE:
        # needed = max(historical_210d, forecast) - current stock
        # =====================================================
        df["future_demand"] = np.maximum(
            df["forecast_qty"],
            df.get("historical_max_210d", 0)
        )

        df["final_needed_qty"] = np.maximum(
            df["future_demand"] - df["stock"],
            0
        )

        df["final_needed_qty"] = np.ceil(df["final_needed_qty"])

        # =====================================================
        # 50% ACTION RULE (YOUR REQUIREMENT)
        # =====================================================
        df["future_coverage_ratio"] = np.where(
            df["future_demand"] > 0,
            df["future_demand"]/ df["stock"],
            1
        )

        df["action_required"] = (
            (df["final_needed_qty"] >= self.MIN_ACTION_QTY) &
            (df["future_coverage_ratio"] >= 0.5)
        )

        # =====================================================
        # EXCESS
        # =====================================================
        df["transferable_excess"] = np.where(
            df["stock"] > df["future_demand"],
            df["stock"] - df["future_demand"],
            0
        )

        return df