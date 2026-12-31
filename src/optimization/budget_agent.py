import pandas as pd
import numpy as np


class BudgetAgent:

    # =========================================================
    # PERCEIVE
    # =========================================================
    def perceive(self, input_data):
        self.state = input_data

    # =========================================================
    # DECIDE
    # =========================================================
    def decide(self):

        orders_df = self.state["orders_df"].copy()
        budget_df = self.state["supplier_budget_df"].copy()

        supplier_id = str(self.state["supplier_id"])
        brand = self.state.get("brand")

        # -------------------------------------------------
        # EMPTY SAFETY
        # -------------------------------------------------
        if orders_df.empty:
            self.state["budget_result"] = pd.DataFrame()
            self.state["summary"] = {}
            return

        # =================================================
        # CLEAN BUDGET TABLE
        # =================================================
        budget_df["supplier_id"] = budget_df["supplier_id"].astype(str)

        filtered_budget = budget_df[
            budget_df["supplier_id"] == supplier_id
        ].copy()

        if brand is not None:
            filtered_budget = filtered_budget[
                filtered_budget["brand"].astype(str) == str(brand)
            ]

        # Use 0 as fallback if no budget found for specific filters, instead of crashing
        if filtered_budget.empty:
            total_budget = 0.0
        else:
            # SAFE numeric conversion
            filtered_budget["budget"] = pd.to_numeric(
                filtered_budget["budget"],
                errors="coerce"
            ).fillna(0)
            total_budget = float(filtered_budget["budget"].sum())

        # =================================================
        # CLEAN ORDERS
        # =================================================
        orders_df["requested_quantity"] = pd.to_numeric(
            orders_df["requested_quantity"],
            errors="coerce"
        ).fillna(0)

        orders_df["avg_unit_price"] = pd.to_numeric(
            orders_df["avg_unit_price"],
            errors="coerce"
        ).fillna(0)

        # remove invalid rows early (IMPORTANT)
        orders_df = orders_df[
            (orders_df["requested_quantity"] > 0) &
            (orders_df["avg_unit_price"] > 0)
        ].copy()

        if orders_df.empty:
            self.state["budget_result"] = pd.DataFrame()
            self.state["summary"] = {}
            return

        # =================================================
        # COST COMPUTATION
        # =================================================
        orders_df["requested_cost"] = (
            orders_df["requested_quantity"] *
            orders_df["avg_unit_price"]
        )

        total_requested_cost = orders_df["requested_cost"].sum()

        # Idea: if the budget permit we can order everything.
        # In case of Over_budget we divide the actual_budget / the needed budget
        # than that ratio will multiplied by the needed quantity for that brand
        if total_requested_cost <= total_budget and total_budget > 0:

            orders_df["approved_quantity"] = orders_df["requested_quantity"]
            orders_df["approved_cost"] = orders_df["requested_cost"]
            orders_df["budget_status"] = "WITHIN_BUDGET"

        # =================================================
        # CASE 2: OVER BUDGET (proportional scaling)
        # =================================================
        else:

            ratio = (
                total_budget / total_requested_cost
                if total_requested_cost > 0 else 0
            )

            orders_df["approved_quantity"] = (
                (orders_df["requested_quantity"] * ratio)
                .round()
                .astype(int)
            )

            orders_df["approved_cost"] = (
                orders_df["approved_quantity"] *
                orders_df["avg_unit_price"]
            )

            orders_df["budget_status"] = "OVER_BUDGET"
            orders_df["budget_ratio"] = ratio

        # =================================================
        # DERIVED METRICS
        # =================================================
        orders_df["unapproved_quantity"] = (
            orders_df["requested_quantity"] -
            orders_df["approved_quantity"]
        )

        orders_df["fill_rate"] = np.where(
            orders_df["requested_quantity"] > 0,
            orders_df["approved_quantity"] / orders_df["requested_quantity"],
            0
        )

        # =================================================
        # IMPORTANT FIX:
        # DO NOT REMOVE ZERO APPROVALS GLOBALLY
        # =================================================
        # Instead keep for traceability
        orders_df["approved_quantity"] = orders_df["approved_quantity"].fillna(0)

        # =================================================
        # SUMMARY
        # =================================================
        approved_total_cost = float(orders_df["approved_cost"].sum())

        self.state["summary"] = {
            "supplier_id": supplier_id,
            "brand": brand,
            "budget": total_budget,
            "requested_cost": float(total_requested_cost),
            "approved_cost": approved_total_cost,
            "remaining_budget": float(total_budget - approved_total_cost),
            "utilization_rate": (
                approved_total_cost / total_budget
                if total_budget > 0 else 0
            )
        }

        self.state["budget_result"] = orders_df

    # =========================================================
    # ACT
    # =========================================================
    def act(self):

        return {
            "orders": self.state.get("budget_result", pd.DataFrame()),
            "summary": self.state.get("summary", {})
        }