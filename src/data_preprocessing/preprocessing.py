import pandas as pd



class PreprocessingAgent:

    def run(self, sales_df: pd.DataFrame, products_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Main entry point for preprocessing agent. This is what the orchestrator will call
        """
        sales_df = self._clean_sales(sales_df)
        products_df = self._standardize_products(products_df)
        sales_df = self._merge_product_info(sales_df, products_df)
        sales_df = self._final_validation(sales_df)
        products_df = self._products_standardisation(products_df)
        return sales_df, products_df

    def _clean_sales(self, sales_df: pd.DataFrame) -> pd.DataFrame:

        sales_df = sales_df.copy()

        # Remove invalid quantities
        sales_df = sales_df[
            sales_df["qté vendu"].notna() &
            (sales_df["qté vendu"] > 0)
        ]

        # Remove non-products
        sales_df = sales_df[sales_df["N° article"] != "TIMBRE"]

        # Remove unwanted divisions
        excluded_divisions = {"CR", "BA", "FR", "GR", "PL", "TR"}
        sales_df = sales_df[~sales_df["Code division"].isin(excluded_divisions)]

        # Price absolute value
        sales_df["montant"] = sales_df["Montant arrondi total"].abs()

        # Convert date
        sales_df["date_of_transaction"] = pd.to_datetime(
            sales_df["Date Trans."],
            errors="coerce"
        )

        sales_df = sales_df[sales_df["date_of_transaction"].notna()]

        return sales_df

    def _standardize_products(self, products_df: pd.DataFrame) -> pd.DataFrame:

        products_df = products_df.copy()

        products_df.columns = products_df.columns.str.strip()

        rename_map = {
            "No Article": "N° article",
            "Groupe Produits": "Code groupe produits",
            "Description Groupe produits": "Description Groupe Produit"
        }

        products_df = products_df.rename(columns=rename_map)

        # Ensure correct merge types
        products_df["N° article"] = products_df["N° article"].astype(str)

        if "Marque" in products_df.columns:
            products_df["Marque"] = products_df["Marque"].astype(str)

        return products_df

    def _merge_product_info(self, sales_df: pd.DataFrame, products_df: pd.DataFrame) -> pd.DataFrame:

        sales_df = sales_df.copy()

        # Ensure same datatype for merge
        sales_df["N° article"] = sales_df["N° article"].astype(str)

        # Remove duplicates before merge
        sales_df = sales_df.drop_duplicates(
            subset=["N° article", "No Point de vente", "date_of_transaction", "qté vendu"]
        )

        products_df = products_df.drop_duplicates(subset=["N° article"])

        merge_cols = [
            "N° article",
            "Code groupe produits",
            "Description Groupe Produit",
            "Sexe",
            "Marque",
            "Qualité"
        ]

        sales_df = sales_df.merge(
            products_df[merge_cols],
            on="N° article",
            how="left",
            suffixes=("", "_product")
        )

        fill_cols = [
            "Code groupe produits",
            "Description Groupe Produit",
            "Sexe",
            "Marque",
            "Qualité"
        ]

        for col in fill_cols:
            sales_df[col] = sales_df[col].combine_first(sales_df[f"{col}_product"])

        sales_df.drop(columns=[f"{c}_product" for c in fill_cols], inplace=True)

        return sales_df


    def _final_validation(self, sales_df: pd.DataFrame) -> pd.DataFrame:

        sales_df = sales_df.copy()

        columns_to_keep = [
            "No Point de vente",
            "N° article",
            "qté vendu",
            "montant",
            "date_of_transaction",
            "Code division",
            "Code catégorie article",
            "Code groupe produits",
            "Sexe",
            "Marque",
            "Promo",
            "Qualité"
        ]

        sales_df = sales_df[columns_to_keep]

        # Fill missing categorical values
        fill_cols = ["Sexe", "Marque", "Qualité", "Code groupe produits"]

        for col in fill_cols:
            sales_df[col] = sales_df[col].fillna("UNKNOWN")

        # Convert to categorical for memory optimization
        cat_cols = [
            "No Point de vente",
            "N° article",
            "Code division",
            "Code catégorie article",
            "Code groupe produits",
            "Sexe",
            "Marque",
            "Promo",
            "Qualité"
        ]

        for col in cat_cols:
            sales_df[col] = sales_df[col].astype("str")

        # Rename it to ML friendly names
        rename_map = {
            "No Point de vente": "store_id",
            "N° article": "product_id",
            "qté vendu": "quantity",
            "montant": "price",
            "Code division": "code_division",
            "Code catégorie article": "code_categorical_product",
            "Code groupe produits": "code_group_products",
            "Sexe": "sex",
            "Marque": "brand",
            "Promo": "promo",
            "Qualité": "quality"
        }

        sales_df = sales_df.rename(columns=rename_map)

        sales_df = sales_df.sort_values(
            ["product_id", "date_of_transaction"]
        )

        return sales_df

    def _products_standardisation(self, products_df: pd.DataFrame) -> pd.DataFrame:
        cols_to_rename = {"Code a barre" : "barre_code",
                          "N° article" : "product_id",
                          "Description" : "product_name",
                          "No fournisseur" : "supplier_id",
                          "Nom fournisseur" : "supplier_name",
                          "Sexe": "sexe",
                          "Marque" : "brand",
                          "Ligne": "Ligne",
                          "Promo" : "promo",
                          "Qualité": "quality",
                          "Division" : "division",
                          "Categorie" : "category",
                          "Code groupe products" : "code_group_products",
                          "Description groupe products" : "description_group_products"}

        products_df = products_df.rename(columns=cols_to_rename)
        
        # Ensure 'description' column exists for backward compatibility if needed
        if "product_name" in products_df.columns:
            products_df["description"] = products_df["product_name"]
            
        return products_df
