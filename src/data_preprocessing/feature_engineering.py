import polars as pl
from src.forecasting.feature_builder import FeatureBuilder
import pandas as pd

class FeatureEngineeringAgent:
    def __init__(self):
        self.builder = FeatureBuilder()

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        pl_df = pl.from_pandas(df)
        pl_df = self.builder.build_features(pl_df)
        return pl_df.to_pandas()
