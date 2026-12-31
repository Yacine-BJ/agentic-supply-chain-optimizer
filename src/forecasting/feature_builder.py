import polars as pl
import numpy as np

class FeatureBuilder:

    def build_features(self, df: pl.DataFrame) -> pl.DataFrame:

        df = df.sort(["store_id", "product_id", "date_of_transaction"])


        df = df.with_columns(
            pl.col("date_of_transaction").dt.truncate("1mo").alias("month")
        )

        df = df.group_by(["store_id","product_id","month"]).agg([
            pl.col("quantity").sum().alias("quantity"),
            pl.col("price").sum().alias("price"),
            pl.col("brand").first(),
            pl.col("quality").first(),
            pl.col("sex").first(),
            pl.col("code_group_products").first()
        ]).rename({"month":"date_of_transaction"})

        df = df.sort(["store_id","product_id","date_of_transaction"])

        df = self._time_features(df)
        df = self._demand_features(df)
        df = self._trend_features(df)
        df = self._velocity_features(df)
        df = self._price_features(df)
        df = self._intermittent_demand_features(df)
        df = self._store_demand_features(df)
        df = self._store_share_feature(df)
        df = self._calendar_features(df)
        df = self._product_lifecycle_features(df)
        df = self._momentum_features(df)
        df = self._category_demand(df)
        df = self.brand_popularity(df)
        df = self._special_days(df)

        df = df.with_columns([
            pl.col("months_since_last_sale").fill_null(12),
            pl.col("store_avg_demand_last_3m").fill_null(0)
        ])
        return df



    def _time_features(self, df):

        df = df.with_columns([
            pl.col("date_of_transaction").dt.month().alias("month")
        ])

        df = df.with_columns([
            (np.sin(2*np.pi*pl.col("month")/12)).alias("month_sin"),
            (np.cos(2*np.pi*pl.col("month")/12)).alias("month_cos"),
        ])

        return df



    def _demand_features(self, df):

        df = df.with_columns([
            pl.col("quantity").shift(1).over(["store_id","product_id"]).alias("lag_1"),
            pl.col("quantity").shift(2).over(["store_id","product_id"]).alias("lag_2"),
            pl.col("quantity").shift(3).over(["store_id","product_id"]).alias("lag_3"),
        ])

        df = df.with_columns([
            pl.col("quantity").shift(1).rolling_mean(3).over(["store_id","product_id"]).alias("rolling_mean_3"),
            pl.col("quantity").shift(1).rolling_std(3).over(["store_id","product_id"]).alias("rolling_std_3")
        ])

        # next month target
        df = df.with_columns(
            pl.col("quantity").shift(-1).over(["store_id","product_id"]).alias("target_quantity")
        )

        return df

    def _price_features(self, df):

        df = df.with_columns([
            (pl.col("price") / (pl.col("quantity")+1e-6)).alias("unit_price")
        ])

        df = df.with_columns([
            pl.col("unit_price").shift(1).rolling_mean(3).over("product_id").alias("price_trend")
        ])

        return df

    def _store_demand_features(self, df):
        df = df.with_columns(
            pl.col("quantity")
            .shift(1)
            .rolling_mean(3)
            .over("store_id")
            .alias("store_avg_demand_last_3m")
        )

        return df

    def _intermittent_demand_features(self, df):

        df = df.with_columns(
            pl.when(pl.col("quantity") > 0)
            .then(pl.col("date_of_transaction"))
            .otherwise(None)
            .alias("sale_month")
        )

        df = df.with_columns(
            pl.col("sale_month")
            .forward_fill()
            .over(["store_id", "product_id"])
            .alias("last_sale_month")
        )

        df = df.with_columns(
            (
                    (pl.col("date_of_transaction") - pl.col("last_sale_month"))
                    .dt.total_days() / 30
            ).alias("months_since_last_sale")
        )

        return df

    def _trend_features(self, df):
        df = df.with_columns([
            pl.col("quantity")
            .shift(1)
            .rolling_mean(2)
            .over(["store_id", "product_id"])
            .alias("recent_demand_2m"),

            pl.col("quantity")
            .shift(1)
            .rolling_mean(4)
            .over(["store_id", "product_id"])
            .alias("recent_demand_4m")
        ])

        df = df.with_columns([
            (pl.col("recent_demand_2m") - pl.col("recent_demand_4m"))
            .alias("demand_trend"),

            (pl.col("recent_demand_2m") /
             (pl.col("recent_demand_4m") + 1e-6))
            .alias("demand_trend_ratio")
        ])

        return df

    def _velocity_features(self, df):
        df = df.with_columns([
            (pl.col("lag_1") - pl.col("lag_2")).alias("demand_velocity"),
            (pl.col("lag_2") - pl.col("lag_3")).alias("demand_velocity_prev")
        ])

        return df

    def _store_share_feature(self, df):
        df = df.with_columns([
            (pl.col("quantity") /
             (pl.col("store_avg_demand_last_3m") + 1e-6))
            .alias("product_store_share")
        ])

        return df

    def _calendar_features(self, df):
        df = df.with_columns([
            pl.col("date_of_transaction").dt.month().alias("month")
        ])

        df = df.with_columns([
            (pl.col("month").is_in([6, 7, 8])).cast(pl.Int8).alias("is_summer"),
            (pl.col("month").is_in([11, 12])).cast(pl.Int8).alias("is_winter"),
        ])

        return df

    def _product_lifecycle_features(self, df):
        df = df.with_columns(
            pl.col("date_of_transaction")
            .min()
            .over("product_id")
            .alias("product_launch_date")
        )

        df = df.with_columns(
            (
                    (pl.col("date_of_transaction") - pl.col("product_launch_date"))
                    .dt.total_days() / 30
            ).alias("product_age_months")
        )

        return df

    def _momentum_features(self, df):
        df = df.with_columns([
            (pl.col("lag_1") - pl.col("lag_2")).alias("momentum_1"),
            (pl.col("lag_2") - pl.col("lag_3")).alias("momentum_2")
        ])

        df = df.with_columns([
            (pl.col("momentum_1") - pl.col("momentum_2"))
            .alias("demand_acceleration")
        ])

        return df

    def _category_demand(self, df):
        df = df.with_columns(
            pl.col("quantity")
            .shift(1)
            .rolling_mean(3)
            .over(["store_id", "code_group_products"])
            .alias("category_trend")
        )

        return df

    def brand_popularity(self, df):
        df = df.with_columns(
            pl.col("quantity")
            .shift(1)
            .rolling_mean(3)
            .over(["store_id", "brand"])
            .alias("brand_trend")
        )
        return df

    def _special_days(self, df):
        df = df.with_columns([

            # gift period before Valentine
            (pl.col("month").is_in([1, 2])).cast(pl.Int8)
            .alias("valentine_period"),

            (pl.col("month") == 5).cast(pl.Int8)
            .alias("mothers_day_period"),

            (pl.col("month") == 11).cast(pl.Int8)
            .alias("black_friday_period"),

            (pl.col("month") == 12).cast(pl.Int8)
            .alias("new_year_period")

        ])

        return df

