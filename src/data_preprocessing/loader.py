import pandas as pd
from pathlib import Path



class DataLoader:
    def __init__(self, data_path: str):
        self.data_path = Path(data_path)

    def load_sales(self, filename:str) -> pd.DataFrame:
        file_path = self.data_path / filename
        return pd.read_csv(file_path)

    def load_inventory(self, filename: str, **kwargs) -> pd.DataFrame:
        file_path = self.data_path / filename
        return pd.read_csv(file_path, **kwargs)

    def load_products(self, filename:str, **kwargs) -> pd.DataFrame:
        file_path = self.data_path / filename
        return pd.read_csv(file_path, **kwargs)

    def load_suppliers_budget(self, filename:str, **kwargs) -> pd.DataFrame:
        file_path = self.data_path / filename
        return pd.read_csv(file_path, **kwargs)