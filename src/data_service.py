# src/data_service.py

import pandas as pd
from src.data_preprocessing.loader import DataLoader
from src.data_preprocessing.preprocessing import PreprocessingAgent
from src.inventory.inventory_preprocessing import InventoryPreprocessing


class DataService:
    """
    Centralized data layer:
    - Loads raw data once
    - Applies preprocessing once
    - Keeps everything in memory
    - Provides clean datasets to agents
    """

    def __init__(self, data_path="data_files"):

        self.data_path = data_path

        # Cached datasets (loaded once)
        self.raw_sales = None
        self.raw_products = None
        self.raw_inventory = None
        self.suppliers = None
        self.sales_processed = None
        self.products_processed = None
        self.inventory_df = None

        self._is_loaded = False

    # -------------------------------------------------
    # 1. LOAD RAW DATA
    # -------------------------------------------------
    def load_raw(self):
        loader = DataLoader(self.data_path)

        self.raw_sales = loader.load_sales("daily_sales.csv")
        self.raw_products = loader.load_products("products.csv")
        self.suppliers = loader.load_suppliers_budget("suppliers_budget.csv")
        self.raw_inventory = loader.load_inventory(
            "inventory.csv",
            decimal=",",
            dtype={
                "Code a barre": str,
                "Marque": str,
                "Ligne": str,
                "No Article": str
            }
        )

    # -------------------------------------------------
    # 2. PREPROCESS DATA
    # -------------------------------------------------
    def preprocess(self):
        inventory_preprocessor = InventoryPreprocessing()
        self.inventory_df = inventory_preprocessor.run(self.raw_inventory)

        preprocessor = PreprocessingAgent()
        self.sales_processed, self.products_processed = preprocessor.run(
            self.raw_sales,
            self.raw_products
        )

    # -------------------------------------------------
    # 3. FULL PIPELINE (SAFE ENTRYPOINT)
    # -------------------------------------------------
    def load_all(self):
        """
        Call once at startup.
        """
        if self._is_loaded:
            return self

        self.load_raw()
        self.preprocess()

        self._is_loaded = True
        return self

    # -------------------------------------------------
    # 4. GETTERS (used by orchestrator)
    # -------------------------------------------------
    def get_sales(self):
        return self.sales_processed

    def get_products(self):
        return self.products_processed

    def get_inventory(self):
        return self.inventory_df

    def get_supplier_budget(self):
        return self.suppliers

    # -------------------------------------------------
    # 5. FILTER HELPERS (optional but useful)
    # -------------------------------------------------
    def get_supplier_products(self, supplier_id):
        return self.products_processed[
            self.products_processed["supplier_id"].astype(str) == str(supplier_id)
        ]["product_id"].unique()

    def get_relevant_sales(self, supplier_id):
        supplier_products = self.get_supplier_products(supplier_id)

        return self.sales_processed[
            self.sales_processed["product_id"].isin(supplier_products)
        ]

    def get_store_list(self):
        return self.sales_processed["store_id"].dropna().unique()

    def get_supplier_list(self):
        return self.products_processed["supplier_id"].dropna().unique()