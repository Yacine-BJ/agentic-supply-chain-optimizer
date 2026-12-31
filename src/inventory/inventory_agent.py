from src.agents.base_agent import BaseAgent
from src.inventory.inventory_feature_builder import Inventory_Feature_Builder

import logging
import numpy as np
import time


class StockTransferAgent(BaseAgent):

    CENTRAL_DEPOT = "WH01"

    # =========================================================
    # INIT
    # =========================================================
    def __init__(self, supplier_id):

        super().__init__()

        self.supplier_id = str(supplier_id)
        self.feature_builder = Inventory_Feature_Builder()

        # =====================================================
        # STATIC REGION MAP (PRODUCTION SAFE)
        # =====================================================
        self.region_map = {
            "S03": "Region_1", "S04": "Region_2", "S02": "Region_2",
            "S20": "Region_1", "S13": "Region_1", "S12": "Region_5",
            "S19": "Region_1", "S27": "Region_1", "S08": "Region_4",
            "S24": "Region_3", "S23": "Region_4", "S22": "Region_4",
            "S07": "Region_1", "S15": "Region_1", "S26": "Region_1",
            "S06": "Region_4", "S18": "Region_1", "S10": "Region_5",
            "S09": "Region_5", "S14": "Region_3", "S25": "Region_1",
            "S11": "Region_1", "S05": "Region_4", "S16": "Region_4",
            "S01": "Region_5", "S17": "Region_1", "S21": "Region_1",
            "WH01": "CENTRAL"
        }

    # =========================================================
    # 1. PERCEIVE
    # =========================================================
    def perceive(self, input_data: dict):

        forecast_df = input_data.get("forecast_df")
        historical_df = input_data.get("historical_df")
        sales_df = input_data.get("sales_processed")
        inventory_df = input_data.get("inventory_df")

        if forecast_df is None or sales_df is None or inventory_df is None:
            raise ValueError("Missing required input data")

        start = time.time()

        coverage_df = self.feature_builder.run(
            forecast_df=forecast_df,
            historical_df=historical_df,
            sales_df=sales_df,
            inventory_df=inventory_df,
            supplier_id=self.supplier_id
        )

        coverage_df["region"] = coverage_df["store_id"].map(self.region_map)

        self.state["coverage_df"] = coverage_df

        logging.info(
            f"[StockTransferAgent] perceive done in {time.time() - start:.2f}s"
        )

    # =========================================================
    # 2. DECIDE
    # =========================================================
    def decide(self):

        coverage_df = self.state.get("coverage_df")

        if coverage_df is None:
            raise ValueError("coverage_df missing")

        start = time.time()
        decisions = []

        # =====================================================
        # GLOBAL DEPOT TRACKING (IMPORTANT FIX)
        # =====================================================
        depot_pool = coverage_df[
            coverage_df["store_id"] == self.CENTRAL_DEPOT
        ].copy()

        depot_remaining = float(
            depot_pool["transferable_excess"].sum()
            if "transferable_excess" in depot_pool.columns else 0
        )

        # =====================================================
        # PROCESS PER PRODUCT
        # =====================================================
        for product_id, product_df in coverage_df.groupby("product_id"):

            shortages = product_df[
                (product_df["status"] == "shortage") &
                (product_df["action_required"] == True)
            ]

            surpluses = product_df[
                product_df["transferable_excess"] > 0
            ].copy()

            # =====================================================
            # NO SURPLUS CASE → DIRECT ORDER ONLY
            # =====================================================
            if surpluses.empty:

                for _, shortage in shortages.iterrows():

                    qty = int(np.ceil(shortage.get("final_needed_qty", 0)))

                    decisions.append({
                        "product_id": product_id,
                        "supplier_id": self.supplier_id,
                        "store_id": shortage["store_id"],
                        "status": "SHORTAGE",
                        "coverage_days": shortage.get("coverage_days"),
                        "total_predicted_quantity": shortage.get("total_predicted_quantity", 0),
                        "recommended_action": [{
                            "type": "ORDER",
                            "quantity": qty,
                            "from_store": None,
                            "to_store": shortage["store_id"]
                        }]
                    })

                continue

            # =====================================================
            # BUILD SURPLUS STRUCTURES
            # =====================================================
            surplus_pool = surpluses.to_dict("records")

            surplus_pool.sort(
                key=lambda x: x.get("transferable_excess", 0),
                reverse=True
            )

            surplus_by_region = {}
            for s in surplus_pool:
                surplus_by_region.setdefault(s.get("region"), []).append(s)

            # =====================================================
            # PROCESS SHORTAGES
            # =====================================================
            for _, shortage in shortages.iterrows():

                store_id = shortage["store_id"]
                region = shortage["region"]

                needed_qty = int(np.ceil(shortage.get("final_needed_qty", 0)))
                actions = []

                # =================================================
                # 1. SAME REGION TRANSFERS
                # =================================================
                for surplus in surplus_by_region.get(region, []):

                    if needed_qty <= 0:
                        break

                    if surplus["store_id"] in [store_id, self.CENTRAL_DEPOT]:
                        continue

                    available = int(surplus.get("transferable_excess", 0))

                    if available <= 0:
                        continue

                    transfer = min(available, needed_qty)

                    actions.append({
                        "type": "TRANSFER",
                        "quantity": transfer,
                        "from_store": surplus["store_id"],
                        "to_store": store_id
                    })

                    surplus["transferable_excess"] -= transfer
                    needed_qty -= transfer

                # =================================================
                # 2. CENTRAL DEPOT
                # =================================================
                if needed_qty > 0 and depot_remaining > 0:

                    transfer = min(depot_remaining, needed_qty)

                    if transfer > 0:
                        actions.append({
                            "type": "TRANSFER",
                            "quantity": transfer,
                            "from_store": self.CENTRAL_DEPOT,
                            "to_store": store_id
                        })

                        depot_remaining -= transfer
                        needed_qty -= transfer

                # =================================================
                # 3. ORDER
                # =================================================
                if needed_qty > 0:
                    actions.append({
                        "type": "ORDER",
                        "quantity": needed_qty,
                        "from_store": None,
                        "to_store": store_id
                    })

                # =================================================
                # RESULT
                # =================================================
                decisions.append({
                    "product_id": product_id,
                    "supplier_id": self.supplier_id,
                    "store_id": store_id,
                    "status": "SHORTAGE",
                    "coverage_days": shortage.get("coverage_days"),
                    "total_predicted_quantity": shortage.get("total_predicted_quantity", 0),
                    "recommended_action": actions or [{
                        "type": "NONE",
                        "quantity": 0,
                        "from_store": None,
                        "to_store": None
                    }]
                })

        self.state["decisions"] = decisions

        logging.info(
            f"[StockTransferAgent] decide done in {time.time() - start:.2f}s"
        )

    # =========================================================
    # 3. ACT
    # =========================================================
    def act(self):
        if "decisions" not in self.state:
            raise ValueError("decisions missing")

        return self.state["decisions"]