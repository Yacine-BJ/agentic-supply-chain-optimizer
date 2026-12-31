import pandas as pd

class InventoryPreprocessing:

    def run(self, inventory_df: pd.DataFrame) -> pd.DataFrame:

        inventory_df = self._data_cleaning(inventory_df)
        inventory_df = self._standardization(inventory_df)
        inventory_df = self._reshape(inventory_df)
        return inventory_df

    def _data_cleaning(self, inventory_df: pd.DataFrame) -> pd.DataFrame:

        # delete the rows with missing product_id
        inventory_df = inventory_df[~inventory_df["Code a barre"].isna()]

        # Define the columns to keep
        metadata_cols = ['No Article', 'No fournisseur', 'Marque', 'Ligne', 'Qualité', 'Division', 'Dernier Cout direct']
        stores_to_keep = [
            'S01', 'S02', 'S03', 'S04', 'S05', 'S06', 'S07', 'S08', 'S09',
            'S10', 'S11', 'S12', 'S13', 'S14', 'S15', 'S16', 'S17', 'S18',
            'S19', 'S20', 'S21', 'S22', 'S23', 'S24', 'S25', 'S26', 'S27', 'WH01'
        ]

        # Create the final list of columns to retain
        final_columns = metadata_cols + stores_to_keep

        # Filter the dataframe safely
        # .intersection ensures we only look for columns that actually exist in the file
        inventory_df = inventory_df[inventory_df.columns.intersection(final_columns)]
        return inventory_df

    def _standardization(self, inventory_df: pd.DataFrame) -> pd.DataFrame:

        cat_cols = ['No Article', 'No fournisseur', 'Marque', 'Ligne']

        for col in cat_cols:
            inventory_df[col] = inventory_df[col].astype('category')

        col_rename = {'No Article': 'product_id', 'No fournisseur': 'supplier_id', 'Marque': 'brand',
                      'Dernier Cout direct': 'price', 'Qualité': 'quality', 'Division': 'division',}

        inventory_df = inventory_df.rename(columns=col_rename)

        return inventory_df

    def _reshape(self, inventory_df: pd.DataFrame) -> pd.DataFrame:
        id_vars = ['product_id', 'supplier_id', 'brand', 'Ligne','quality','division', 'price']

        # Detect store columns dynamically
        store_cols = [col for col in inventory_df.columns if col not in id_vars]

        # Wide → long
        inventory_df = inventory_df.melt(
            id_vars=id_vars,
            value_vars=store_cols,
            var_name='store_id',
            value_name='stock'
        )

        # Clean stock
        inventory_df["stock"] = pd.to_numeric(
            inventory_df["stock"], errors="coerce"
        ).fillna(0)

        inventory_df["stock"] = inventory_df["stock"].clip(lower=0)

        return inventory_df


