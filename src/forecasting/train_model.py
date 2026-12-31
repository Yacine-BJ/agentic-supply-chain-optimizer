import pandas as pd
import lightgbm as lgb
import numpy as np
import joblib
import logging
import json
from sklearn.metrics import mean_squared_error, mean_absolute_error

logging.basicConfig(level=logging.INFO)

class ModelTraining:

    def __init__(self):
        self.model = None

        self.categorical_features = [
            'store_id',
            'product_id',
            'brand',
            'quality',
            'sex',
            'code_group_products'
        ]

        # Monthly features
        self.features = [
            'lag_1',
            'lag_2',
            'lag_3',
            'rolling_mean_3',
            'rolling_std_3',

            'month_sin',
            'month_cos',

            'unit_price',
            'price_trend',

            'months_since_last_sale',
            'store_avg_demand_last_3m',

            'recent_demand_2m',
            'recent_demand_4m',
            'demand_trend',
            'demand_trend_ratio',

            'demand_velocity',
            'product_store_share',
            'demand_velocity_prev',
            'is_summer',
            'is_winter',
            'product_age_months',
            'momentum_1',
            'momentum_2',
            'demand_acceleration',
            'category_trend',
            'brand_trend',
            'valentine_period','mothers_day_period', 'black_friday_period', 'new_year_period'
        ]

    def _validate_columns(self, df):
        required = set(self.features + self.categorical_features + ["target_quantity","date_of_transaction"])
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {missing}")

    def _preprocess(self, df):
        df = df.sort_values(["store_id","product_id","date_of_transaction"])
        for col in self.categorical_features:
            df[col] = df[col].astype("category")
        for col in self.features:
            if col in df.columns and df[col].dtype != "category":
                df[col] = df[col].ffill().fillna(0)
        df["quantity"] = df["quantity"].fillna(0)
        return df

    def model_training(self, df: pd.DataFrame):
        logging.info("Starting production training pipeline")

        # 1. Ensure date is actual datetime objects
        df["date_of_transaction"] = pd.to_datetime(df["date_of_transaction"])

        self._validate_columns(df)
        df = self._preprocess(df)

        # Drop rows where target is null
        df = df.dropna(subset=["target_quantity"])

        # 2. Dynamic splitting (Avoids hard-coding dates that might break)
        # Using the last 45 days for test, and the 45 days before that for validation
        max_date = df["date_of_transaction"].max()
        split_test = max_date - pd.Timedelta(days=45)
        split_val = split_test - pd.Timedelta(days=45)

        logging.info(f"Data range: {df['date_of_transaction'].min()} to {max_date}")
        logging.info(f"Splitting: Val starts {split_val.date()}, Test starts {split_test.date()}")

        train = df[df["date_of_transaction"] < split_val].copy()
        val = df[(df["date_of_transaction"] >= split_val) & (df["date_of_transaction"] < split_test)].copy()
        test = df[df["date_of_transaction"] >= split_test].copy()

        # 3. Critical Safety Check
        if test.empty:
            raise ValueError(f"Test set is empty! Check filters. Max date in data: {max_date}")
        if val.empty:
            raise ValueError("Validation set is empty! Not enough data for the chosen window.")

        X_train = train[self.features + self.categorical_features]
        y_train = train["target_quantity"]
        X_val = val[self.features + self.categorical_features]
        y_val = val["target_quantity"]
        X_test = test[self.features + self.categorical_features]
        y_test = test["target_quantity"]

        model = lgb.LGBMRegressor(
            objective="poisson",  # best for count demand
            learning_rate=0.02,  # slower learning improves stability
            n_estimators=4000,

            num_leaves=31,  # smaller trees avoid overfitting
            max_depth=8,  # prevent deep memorization

            min_child_samples=120,  # very important for sparse demand
            min_child_weight=1e-3,

            subsample=0.8,
            subsample_freq=1,

            colsample_bytree=0.8,

            reg_alpha=0.5,  # L1 regularization
            reg_lambda=1.5,  # L2 regularization

            random_state=42
        )

        logging.info("Training LightGBM model...")
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="rmse",
            categorical_feature=self.categorical_features,
            callbacks=[lgb.early_stopping(200), lgb.log_evaluation(100)]
        )

        self.model = model

        # Predict test
        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)

        logging.info(f"Test RMSE: {rmse}")
        logging.info(f"Test MAE: {mae}")

        joblib.dump({
            "model": model,
            "features": X_train.columns.tolist()
        }, "src/models/lightgbm_model_production.pkl")

        # save categorical feature mappings
        cat_cols = X_train.select_dtypes("category").columns
        cat_maps = {col: X_train[col].cat.categories.tolist() for col in cat_cols}

        with open("src/models/model_cat_maps.json", "w") as f:
            json.dump(cat_maps, f)

        return model, rmse, mae