import dash
from dash import dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data_service import DataService
from src.agents.orchestrator_agent import OrchestratorAgent


# =========================================================
# 1. LOAD DATA ONCE
# =========================================================
data_service = DataService("data_files").load_all()

sales_processed = data_service.get_sales()
products_processed = data_service.get_products()


# =========================================================
# 2. UI OPTIONS
# =========================================================
supplier_map = (
    products_processed[['supplier_id', 'supplier_name']]
    .drop_duplicates()
    .set_index('supplier_id')['supplier_name']
    .to_dict()
)

supplier_options = [
    {"label": str(supplier_map.get(s, s)), "value": str(s)}
    for s in sorted(products_processed["supplier_id"].dropna().astype(str).unique())
]

store_options = [
    {"label": str(s), "value": str(s)}
    for s in sorted(sales_processed["store_id"].dropna().astype(str).unique())
]


def get_brand_options(supplier_id):
    df = products_processed
    if supplier_id:
        df = df[df["supplier_id"].astype(str) == str(supplier_id)]

    return [
        {"label": str(b), "value": str(b)}
        for b in sorted(df["brand"].dropna().unique())
    ]


# =========================================================
# 3. ORCHESTRATOR
# =========================================================
orchestrator = OrchestratorAgent(data_service)


# =========================================================
# 4. APP INIT
# =========================================================
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
    suppress_callback_exceptions=True
)


# =========================================================
# 5. LAYOUT
# =========================================================
app.layout = html.Div([

    # --- NAVBAR / HEADER ---
    dbc.Navbar(
        dbc.Container([
            html.A(
                dbc.Row([
                    dbc.Col(dbc.NavbarBrand("Supply Chain Advisor", className="ms-2", style={"fontSize": "24px", "fontWeight": "bold"})),
                ], align="center", className="g-0"),
                href="/",
                style={"textDecoration": "none"},
            ),
            dbc.Nav([
                dbc.NavItem(dbc.NavLink("Inventory Optimization", id="nav-optimizer", href="#", active=True)),
                dbc.NavItem(dbc.NavLink("Analytics Dashboard", id="nav-dashboard", href="#")),
            ], navbar=True, className="ms-auto"),
        ], fluid=True),
        color="primary",
        dark=True,
        className="mb-4 shadow-sm"
    ),

    dbc.Container([
        html.Div(id="tab-content")
    ], fluid=True),

    dcc.Store(id="active-tab-store", data="tab-optimizer")

])


# =========================================================
# 6. CALLBACKS FOR NAVIGATION
# =========================================================
@app.callback(
    [Output("active-tab-store", "data"),
     Output("nav-optimizer", "active"),
     Output("nav-dashboard", "active")],
    [Input("nav-optimizer", "n_clicks"),
     Input("nav-dashboard", "n_clicks")],
    [State("active-tab-store", "data")],
    prevent_initial_call=True
)
def update_navigation(opt_clicks, dash_clicks, current_tab):
    ctx = dash.callback_context
    if not ctx.triggered:
        return current_tab, True, False
    
    button_id = ctx.triggered[0]["prop_id"].split(".")[0]
    
    if button_id == "nav-optimizer":
        return "tab-optimizer", True, False
    else:
        return "tab-dashboard", False, True


@app.callback(
    Output("tab-content", "children"),
    Input("active-tab-store", "data")
)
def render_tab_content(active_tab):

    if active_tab == "tab-optimizer":

        return dbc.Row([

            # ---------------- SIDEBAR ----------------
            dbc.Col([

                dbc.Card([

                    dbc.CardHeader("Filters"),

                    dbc.CardBody([

                        html.Div([
                            html.Label("Store ID", className="fw-bold"),
                            dcc.Dropdown(id="store", options=store_options, className="mb-3"),
                        ]),

                        html.Div([
                            html.Label("Supplier ID", className="fw-bold"),
                            dcc.Dropdown(id="supplier", options=supplier_options, className="mb-3"),
                        ]),

                        html.Div([
                            html.Label("Brand", className="fw-bold"),
                            dcc.Dropdown(id="brand", options=[], className="mb-3"),
                        ]),

                        html.Div([
                            html.Label("Start Date", className="fw-bold d-block"),
                            dcc.DatePickerSingle(
                                id="start_date",
                                date=pd.Timestamp.today(),
                                className="mb-4",
                                style={"width": "100%"}
                            ),
                        ]),

                        dbc.Button("Run Forecast", id="forecast_btn", color="primary", className="w-100 mb-2 shadow-sm"),
                        dbc.Button("Run Transfer", id="transfer_btn", color="info", className="w-100 mb-2 shadow-sm", style={"color": "white"}),
                        dbc.Button("Run Budget Allocation", id="budget_btn", color="warning", className="w-100 mb-3 shadow-sm"),
                        html.Hr(),
                        dbc.Button("Download Results", id="download_btn", color="success", className="w-100 shadow-sm"),

                    ])
                ])

            ], md=3),

            # ---------------- MAIN ----------------
            dbc.Col([

                dbc.Row([

                    dbc.Col(dbc.Card([
                        dbc.CardBody([
                            html.H6("Total Transfer", className="card-subtitle text-muted mb-1"),
                            html.H4(id="kpi_transfer", children="0", className="card-title fw-bold text-primary")
                        ])
                    ], className="shadow-sm"), md=3),

                    dbc.Col(dbc.Card([
                        dbc.CardBody([
                            html.H6("Total Order", className="card-subtitle text-muted mb-1"),
                            html.H4(id="kpi_order", children="0", className="card-title fw-bold text-success")
                        ])
                    ], className="shadow-sm"), md=3),

                    dbc.Col(dbc.Card([
                        dbc.CardBody([
                            html.H6("Budget Utilization", className="card-subtitle text-muted mb-1"),
                            html.H4(id="kpi_budget_utilization", children="0%", className="card-title fw-bold text-warning")
                        ])
                    ], className="shadow-sm"), md=3),

                    dbc.Col(dbc.Card([
                        dbc.CardBody([
                            html.H6("Approved Cost", className="card-subtitle text-muted mb-1"),
                            html.H4(id="kpi_approved_cost", children="0", className="card-title fw-bold text-info")
                        ])
                    ], className="shadow-sm"), md=3),

                ], className="mb-4"),

                dbc.Card([

                    dbc.CardHeader("Results"),

                    dbc.CardBody([

                        dash_table.DataTable(
                            id="output_table",
                            columns=[],
                            data=[],
                            page_size=15,
                            sort_action="native",
                            filter_action="native",
                            style_table={"overflowX": "auto"},
                            style_cell={
                                "textAlign": "left", 
                                "padding": "12px",
                                "fontFamily": "Segoe UI, Tahoma, Geneva, Verdana, sans-serif",
                                "fontSize": "14px"
                            },
                            style_header={
                                "backgroundColor": "#f8f9fa",
                                "fontWeight": "bold",
                                "borderBottom": "2px solid #dee2e6"
                            },
                            style_data_conditional=[
                                {
                                    'if': {'row_index': 'odd'},
                                    'backgroundColor': 'rgb(248, 248, 248)'
                                }
                            ]
                        ),

                        dcc.Download(id="download_dataframe_csv"),

                    ])
                ])

            ], md=9)

        ])

    # ---------------- DASHBOARD TAB ----------------
    sales = data_service.get_sales()
    sales["revenue"] = sales["quantity"] * sales["price"]
    
    # 1. Total KPI Cards
    total_revenue = sales["revenue"].sum()
    total_qty = sales["quantity"].sum()
    unique_products = sales["product_id"].nunique()
    unique_stores = sales["store_id"].nunique()

    # 2. Sales Trend (Monthly)
    sales["month_dt"] = sales["date_of_transaction"].dt.to_period("M").dt.to_timestamp()
    trend_df = sales.groupby("month_dt").agg({"revenue": "sum", "quantity": "sum"}).reset_index()
    
    # 3. Top Brands & Code Division Repartition
    top_brands = sales.groupby("brand")["revenue"].sum().nlargest(10).reset_index()
    # Join with products to get brand names (using supplier_name as proxy for brand name)
    brand_names = products_processed[['brand', 'supplier_name']].drop_duplicates().groupby('brand')['supplier_name'].first().reset_index()
    top_brands = top_brands.merge(brand_names, on="brand", how="left")
    # If supplier_name is missing, fallback to brand code
    top_brands['brand_display'] = top_brands['supplier_name'].fillna(top_brands['brand'].astype(str))

    division_repartition = sales.groupby("code_division")["revenue"].sum().reset_index()

    # 4. Store Performance
    store_perf = sales.groupby("store_id")["revenue"].sum().reset_index().sort_values("revenue", ascending=False)

    # TREND ROW
    # Create figure with secondary y-axis
    fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig_trend.add_trace(
        go.Scatter(x=trend_df["month_dt"], y=trend_df["revenue"], name="Revenue", mode="lines"),
        secondary_y=False,
    )
    
    fig_trend.add_trace(
        go.Scatter(x=trend_df["month_dt"], y=trend_df["quantity"], name="Quantity", mode="lines"),
        secondary_y=True,
    )
    
    fig_trend.update_layout(
        template="plotly_white",
        xaxis_title="Month",
        yaxis_title="Revenue (TND)",
        yaxis2_title="Quantity",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    return html.Div([
        # KPI ROW
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H6("Total Revenue", className="card-subtitle text-muted"),
                    html.H3(f"{total_revenue:,.0f} TND", className="card-title")
                ])
            ], className="border-start border-primary border-4 shadow-sm"), md=3),
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H6("Total Quantity", className="card-subtitle text-muted"),
                    html.H3(f"{total_qty:,.0f}", className="card-title")
                ])
            ], className="border-start border-success border-4 shadow-sm"), md=3),
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H6("Unique Products", className="card-subtitle text-muted"),
                    html.H3(f"{unique_products}", className="card-title")
                ])
            ], className="border-start border-info border-4 shadow-sm"), md=3),
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H6("Active Stores", className="card-subtitle text-muted"),
                    html.H3(f"{unique_stores}", className="card-title")
                ])
            ], className="border-start border-warning border-4 shadow-sm"), md=3),
        ], className="mb-4"),

        # TREND ROW
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("Sales Trend (Revenue & Quantity)", className="fw-bold"),
                dbc.CardBody(dcc.Graph(figure=fig_trend))
            ], className="shadow-sm mb-4"), width=12)
        ]),

        # BAR/PIE CHARTS ROW
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("Revenue Repartition by Division", className="fw-bold"),
                dbc.CardBody(dcc.Graph(
                    figure=px.pie(division_repartition, values="revenue", names="code_division",
                                  hole=0.4, template="plotly_white")
                ))
            ], className="shadow-sm"), md=6),

            dbc.Col(dbc.Card([
                dbc.CardHeader("Top 6 Brands by Revenue", className="fw-bold"),
                dbc.CardBody(dcc.Graph(
                    figure=px.bar(top_brands, x="revenue", y="brand_display", orientation="h",
                                  labels={"revenue": "Revenue (TND)", "brand_display": "Brand"},
                                  template="plotly_white").update_layout(yaxis={'categoryorder':'total ascending'})
                ))
            ], className="shadow-sm"), md=6),
        ], className="mb-4"),

        # STORE PERFORMANCE ROW
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("Revenue by Store", className="fw-bold"),
                dbc.CardBody(dcc.Graph(
                    figure=px.bar(store_perf, x="store_id", y="revenue",
                                  labels={"revenue": "Revenue (TND)", "store_id": "Store ID"},
                                  template="plotly_white")
                ))
            ], className="shadow-sm mb-4"), width=12)
        ])
    ])


# =========================================================
# 7. BRAND UPDATE
# =========================================================
@app.callback(
    Output("brand", "options"),
    Input("supplier", "value")
)
def update_brand(supplier_id):
    return get_brand_options(supplier_id)


# =========================================================
# 8. HELPERS
# =========================================================
def enrich_results(df, is_budget=False):
    if df is None or df.empty:
        return df

    # We select columns that exist in products_processed to avoid KeyError
    cols_to_select = ["product_id", "supplier_id", "supplier_name"]
    if "product_name" in products_processed.columns:
        cols_to_select.append("product_name")

    prod_info = products_processed[cols_to_select].drop_duplicates()

    enriched = df.merge(prod_info, on=["product_id", "supplier_id"], how="left")

    # Reorder columns: supplier_id, supplier_name, product_id, product_name, then others
    cols = enriched.columns.tolist()

    if is_budget:
        # restructer the table of budget_allocation store_id, suplier_id, supplier_name,
        # product_id, product_name, total_predicted_quantity, requested_quantity,
        # approved_quantity, approved_cost, unapproved_quantity
        start_cols = [
            "store_id", "supplier_id", "supplier_name", "product_id", "product_name",
            "total_predicted_quantity", "requested_quantity", "approved_quantity",
            "approved_cost", "unapproved_quantity"
        ]
    else:
        start_cols = ["supplier_id", "supplier_name", "product_id", "product_name"]

    # remove brand, quality, price, daily_abg_adjusted
    cols_to_remove = ["brand", "quality", "price", "daily_avg_adjusted"]
    enriched = enriched.drop(columns=[c for c in cols_to_remove if c in enriched.columns])

    # Filter out start_cols that actually exist
    existing_start_cols = [c for c in start_cols if c in enriched.columns]
    other_cols = [c for c in enriched.columns if c not in existing_start_cols]

    enriched = enriched[existing_start_cols + other_cols]

    # Show only 2 decimals in tables
    for col in enriched.select_dtypes(include=['float']).columns:
        enriched[col] = enriched[col].round(2)

    return enriched


# =========================================================
# 9. MAIN PIPELINE (FIXED)
# =========================================================
@app.callback(
    Output("output_table", "columns"),
    Output("output_table", "data"),

    Output("kpi_transfer", "children"),
    Output("kpi_order", "children"),
    Output("kpi_budget_utilization", "children"),
    Output("kpi_approved_cost", "children"),

    Input("forecast_btn", "n_clicks"),
    Input("transfer_btn", "n_clicks"),
    Input("budget_btn", "n_clicks"),

    State("store", "value"),
    State("supplier", "value"),
    State("brand", "value"),
    State("start_date", "date")
)
def run_pipeline(f, t, b, store_id, supplier_id, brand, start_date):

    ctx = dash.callback_context
    if not ctx.triggered:
        return [], [], "0", "0", "0%", "0"

    button_id = ctx.triggered[0]["prop_id"].split(".")[0]

    orchestrator.perceive({
        "store_id": store_id,
        "supplier_id": supplier_id,
        "brand": brand,
        "start_date": start_date,
        "horizon": 30
    })

    # =====================================================
    # FORECAST
    # =====================================================
    if button_id == "forecast_btn":

        df = orchestrator._run_forecast()
        df = enrich_results(df[df["store_id"] == store_id])

        return (
            [{"name": c, "id": c} for c in df.columns],
            df.to_dict("records"),
            "0", "0", "0%", "0"
        )

    # =====================================================
    # TRANSFER
    # =====================================================
    if button_id == "transfer_btn":

        result = orchestrator.decide()
        df = pd.DataFrame(result["decisions"])

        transfer = order = 0

        if not df.empty and "recommended_action" in df.columns:
            df = df.explode("recommended_action")
            actions = pd.json_normalize(df["recommended_action"])
            df = pd.concat([df.drop(columns=["recommended_action"]), actions], axis=1)

            df = df[df["type"] != "NONE"]
            df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0)

            transfer = df[df["type"] == "TRANSFER"]["quantity"].sum()
            order = df[df["type"] == "ORDER"]["quantity"].sum()

        df = enrich_results(df)

        return (
            [{"name": c, "id": c} for c in df.columns],
            df.to_dict("records"),
            str(int(transfer)),
            str(int(order)),
            "0%",
            "0"
        )

    # =====================================================
    # BUDGET
    # =====================================================
    if button_id == "budget_btn":
        result = orchestrator.decide(budget_only=True)

        orders = result.get("budget_orders", pd.DataFrame())
        summary = result.get("budget_summary", {})

        if orders.empty:
            return [], [], "0", "0", "0%", "0"

        orders = enrich_results(orders, is_budget=True)

        util = summary.get("utilization_rate", 0) * 100
        cost = summary.get("approved_cost", 0)

        return (
            [{"name": c, "id": c} for c in orders.columns],
            orders.to_dict("records"),
            "0",
            "0",
            f"{util:.1f}%",
            f"{cost:,.0f}"
        )

    return [], [], "0", "0", "0%", "0"


@app.callback(
    Output("download_dataframe_csv", "data"),
    Input("download_btn", "n_clicks"),
    State("output_table", "data"),
    prevent_initial_call=True
)
def download_csv(n_clicks, table_data):
    if not table_data:
        return None
    df = pd.DataFrame(table_data)
    return dcc.send_data_frame(df.to_csv, "results.csv", index=False)


# =========================================================
# 10. RUN
# =========================================================
if __name__ == "__main__":
    app.run(debug=True)