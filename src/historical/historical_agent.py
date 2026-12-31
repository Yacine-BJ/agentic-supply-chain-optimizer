import pandas as pd


class HistoricalDemandAgent:

    def __init__(self):
        self.state = {}

    # -------------------------------------------------
    # PERCEIVE
    # -------------------------------------------------
    def perceive(self, input_data):
        self.state.update(input_data)

    # -------------------------------------------------
    # DECIDE
    # -------------------------------------------------
    def decide(self):

        store_id = self.state.get("store_id")
        supplier_id = str(self.state["supplier_id"])
        brand = self.state.get("brand")
        reference_date = pd.to_datetime(self.state.get("reference_date"))

        sales_df = self.state["sales_df"].copy()
        products_df = self.state["products_df"]

        periods = self.state.get(
            "periods",
            [3, 7, 15, 30, 60, 90, 120, 150, 210]
        )

        # -------------------------------------------------
        # 1. FILTER SUPPLIER PRODUCTS
        # -------------------------------------------------
        supplier_products = set(
            products_df.loc[
                products_df["supplier_id"].astype(str) == supplier_id,
                "product_id"
            ]
        )

        df = sales_df[
            sales_df["product_id"].isin(supplier_products)
        ].copy()

        # -------------------------------------------------
        # 2. OPTIONAL FILTERS
        # -------------------------------------------------
        if store_id is not None:
            df = df[df["store_id"] == store_id]

        if brand is not None and "brand" in df.columns:
            df = df[df["brand"].astype(str) == str(brand)]

        # -------------------------------------------------
        # 3. DATE FILTER
        # -------------------------------------------------
        df["date_of_transaction"] = pd.to_datetime(df["date_of_transaction"], errors="coerce")
        df = df[df["date_of_transaction"] < reference_date]

        # -------------------------------------------------
        # 4. SAFETY CHECK
        # -------------------------------------------------
        if df.empty:
            self.state["result"] = pd.DataFrame(
                columns=["store_id", "product_id"] +
                        [f"qty_last_{p}d" for p in periods]
            )
            return

        # -------------------------------------------------
        # 5. CLEAN DATA
        # -------------------------------------------------
        df = df.dropna(subset=["store_id", "product_id", "date_of_transaction"])
        df = df.sort_values(["store_id", "product_id", "date_of_transaction"])

        df = df.set_index("date_of_transaction")

        results = []

        # -------------------------------------------------
        # 6. FEATURE ENGINEERING
        # -------------------------------------------------
        for (store, product), group in df.groupby(["store_id", "product_id"]):

            group = group.sort_index()

            row = {
                "store_id": store,
                "product_id": product
            }

            for p in periods:

                window_sum = (
                    group["quantity"]
                    .rolling(f"{p}D", min_periods=1)
                    .sum()
                    .iloc[-1]
                )

                row[f"qty_last_{p}d"] = float(window_sum)

            results.append(row)

        self.state["result"] = pd.DataFrame(results)

    # -------------------------------------------------
    # ACT
    # -------------------------------------------------
    def act(self):
        df = self.state.get("result", pd.DataFrame())

        # HARD GUARANTEE for downstream merges
        if not df.empty:
            df["store_id"] = df["store_id"].astype(str)
            df["product_id"] = df["product_id"].astype(str)

        return df