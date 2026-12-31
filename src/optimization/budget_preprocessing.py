import pandas as pd
import numpy as np
import json


class BudgetPreprocessing:

    # =========================================================
    # PUBLIC ENTRY
    # =========================================================
    def run(self, decisions, coverage_df, preprocessed_sales) -> pd.DataFrame:

        filtered_decisions = self._order_filtered(decisions)
        print("STEP 1 - filtered_decisions:", filtered_decisions.shape)

        if filtered_decisions.empty:
            print("⚠️ No ORDER actions found")
            return pd.DataFrame()

        coverage_df = self._normalize_coverage(coverage_df)

        base_df = self._join_df(filtered_decisions, coverage_df)
        print("STEP 2 - after join_df:", base_df.shape)

        base_df = self._join_df2(base_df, preprocessed_sales)
        print("STEP 3 - after join_df2:", base_df.shape)

        return base_df

    # =========================================================
    # STEP 0 - NORMALIZE COVERAGE SCHEMA (CRITICAL FIX)
    # =========================================================
    def _normalize_coverage(self, coverage_df: pd.DataFrame) -> pd.DataFrame:

        df = coverage_df.copy()

        # If empty but has no columns, initialize them
        if df.empty and len(df.columns) == 0:
            df = pd.DataFrame(columns=["product_id", "store_id", "supplier_id"])

        # Required columns (always enforced)
        if "product_id" not in df.columns or "store_id" not in df.columns:
            raise ValueError("coverage_df must contain product_id and store_id")

        # Optional safe defaults
        defaults = {
            "supplier_id": None,
            "brand": "unknown",
            "quality": 1.0,
            "price": 0.0,
            "velocity": 0.0,
            "daily_avg_adjusted": 0.0,
            "total_predicted_quantity": 0.0
        }

        for col, default_val in defaults.items():
            if col not in df.columns:
                df[col] = default_val

        # Numeric safety
        numeric_cols = [
            "quality",
            "price",
            "velocity",
            "daily_avg_adjusted",
            "total_predicted_quantity"
        ]

        for c in numeric_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

        return df

    # =========================================================
    # STEP 1 - EXTRACT ORDER ACTIONS
    # =========================================================
    def _order_filtered(self, decisions):

        if isinstance(decisions, str):
            decisions = json.loads(decisions)

        if not isinstance(decisions, list):
            raise ValueError("decisions must be a list of dicts")

        rows = []

        for row in decisions:

            if not isinstance(row, dict):
                continue

            actions = row.get("recommended_action", [])

            for action in actions:

                if not isinstance(action, dict):
                    continue

                if action.get("type") != "ORDER":
                    continue

                qty = action.get("quantity", 0)

                if qty <= 0:
                    continue

                rows.append({
                    "product_id": row.get("product_id"),
                    "store_id": row.get("store_id"),
                    "coverage_days": row.get("coverage_days", 0),
                    "total_predicted_quantity": row.get("total_predicted_quantity", 0),
                    "requested_quantity": int(qty)
                })

        df = pd.DataFrame(rows)

        if df.empty:
            return df

        # We must keep coverage_days or other product-store specific info
        # if we want to join with coverage later.
        # But wait, coverage_days is also in coverage_df.
        return df.groupby(
            ["product_id", "store_id"],
            as_index=False
        ).agg({
            "requested_quantity": "sum",
            "total_predicted_quantity": "sum"
        })

    # =========================================================
    # STEP 2 - JOIN WITH COVERAGE
    # =========================================================
    def _join_df(self, filtered_decisions, coverage_df):

        required_cols = ["product_id", "store_id"]

        missing = [c for c in required_cols if c not in coverage_df.columns]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        selected_cols = [
            "product_id",
            "store_id",
            "supplier_id",
            "brand",
            "quality",
            "price",
            "velocity",
            "daily_avg_adjusted",
            "total_predicted_quantity"
        ]

        available_cols = [c for c in selected_cols if c in coverage_df.columns and c not in filtered_decisions.columns]
        # Always include the join keys if they are not in filtered_decisions (though they should be)
        for k in required_cols:
            if k not in available_cols:
                available_cols.append(k)

        coverage_subset = coverage_df[available_cols].copy()

        return filtered_decisions.merge(
            coverage_subset,
            on=required_cols,
            how="left"
        )

    # =========================================================
    # STEP 3 - SALES FEATURES
    # =========================================================
    def _join_df2(self, filtered_df, sales_df):

        required_cols = ["product_id", "store_id", "price", "quantity"]

        missing = [c for c in required_cols if c not in sales_df.columns]

        if missing:
            raise ValueError(f"sales_df missing columns: {missing}")

        df = sales_df[required_cols].copy()

        df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0)
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0)

        df = df[df["quantity"] > 0]

        df["revenue"] = df["price"] * df["quantity"]

        grouped = df.groupby(
            ["product_id", "store_id"],
            as_index=False
        ).agg(
            total_revenue=("revenue", "sum"),
            total_quantity=("quantity", "sum")
        )

        grouped["avg_unit_price"] = (
            grouped["total_revenue"] / grouped["total_quantity"].replace(0, np.nan)
        ).fillna(0)

        return filtered_df.merge(
            grouped[["product_id", "store_id", "avg_unit_price"]],
            on=["product_id", "store_id"],
            how="left"
        )