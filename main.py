from src.historical.historical_agent import HistoricalDemandAgent
from src.data_service import DataService

# ------------------------------
# TEST HISTORICAL AGENT
# ------------------------------
historical_agent = HistoricalDemandAgent()
data_service = DataService().load_all()
historical_agent.perceive({
    "store_id": "S03",
    "supplier_id": "SUPPLIER_ID",
    "brand": None,  # or "002"
    "reference_date": "2026-05-03",
    "sales_df": data_service.get_sales(),
    "products_df": data_service.get_products(),
    "periods": [3, 7, 15, 30, 60, 90, 120, 150, 210]
})

historical_agent.decide()
historical_df = historical_agent.act()

print("Historical output:")
print(historical_df.head())
print("Shape:", historical_df.shape)

historical_df.to_csv("data_files/historical_debug.csv", index=False)