import pandas as pd
import polars as pl
import joblib
import json
from src.agents.base_agent import BaseAgent
import numpy as np

class ForecastingAgent(BaseAgent):

    def __init__(self, model_path, feature_builder):
        super().__init__()

        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.model_features = bundle["features"]
        self.feature_builder = feature_builder

        with open("src/models/model_cat_maps.json", "r") as f:
            self.cat_maps = json.load(f)


    def perceive(self, input_data):

        self.state["store_id"] = input_data["store_id"]
        self.state["supplier_id"] = input_data["supplier_id"]
        self.state["brand"] = input_data.get("brand")

        self.state["sales_df"] = input_data["sales_df"]
        self.state["products_df"] = input_data["products_df"]

        self.state["start_date"] = pd.to_datetime(input_data["start_date"])
        self.state["horizon"] = input_data.get("horizon", 30)


    def decide(self):

        store_id = self.state["store_id"]
        supplier_id = self.state["supplier_id"]
        brand = self.state["brand"]

        start_date = self.state["start_date"]
        sales_df = self.state["sales_df"]
        products_df = self.state["products_df"]


        supplier_products = products_df[
            products_df["supplier_id"] == supplier_id
        ]["product_id"].unique()

        if len(supplier_products) == 0:
            raise ValueError(f"No products for supplier {supplier_id}")


        history = sales_df[
            (sales_df["store_id"] == store_id) &
            (sales_df["product_id"].isin(supplier_products))
        ].copy()

        if brand:
            history = history[history["brand"].astype(str) == str(brand)]

        history = history[history["date_of_transaction"] < start_date]

        if history.empty:
            # If no history, we return a DataFrame with 0 predictions for all products
            forecast_df = pd.DataFrame({
                "store_id": [store_id] * len(supplier_products),
                "product_id": supplier_products,
                "supplier_id": [supplier_id] * len(supplier_products),
                "total_predicted_quantity": [0] * len(supplier_products)
            })
            self.state["forecast"] = forecast_df
            return

        history = history.sort_values(
            ["store_id", "product_id", "date_of_transaction"]
        )


        df_features = pl.from_pandas(history)

        df_features = self.feature_builder.build_features(df_features)

        df_features = df_features.to_pandas()

        df_features = df_features.sort_values(
            ["product_id", "date_of_transaction"]
        )


        latest_features = df_features.groupby("product_id").tail(1).copy()

        # PREPARE MODEL INPUT

        for col in self.model_features:
            if col not in latest_features.columns:
                latest_features[col] = 0

        # categorical handling
        for col, cats in self.cat_maps.items():
            if col in latest_features.columns:
                latest_features[col] = pd.Categorical(
                    latest_features[col],
                    categories=cats
                )

        # PREDICT

        preds = self.model.predict(latest_features[self.model_features])

        latest_features["total_predicted_quantity"] = (
            np.ceil(preds.clip(0)).astype(int)
        )

        # OUTPUT

        forecast_df = latest_features[[
            "store_id",
            "product_id"
        ]].copy()

        forecast_df["supplier_id"] = supplier_id
        forecast_df["total_predicted_quantity"] = latest_features[
            "total_predicted_quantity"
        ]

        self.state["forecast"] = forecast_df.reset_index(drop=True)

        df_features.to_csv("data_files/debug_features.csv", index=False)
    # ACTION

    def act(self):

        forecast_df = self.state["forecast"]

        return forecast_df