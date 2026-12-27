import pandas as pd

# Columns to drop, grouped by reason (decisions come from notebook/EDA.ipynb)
DROP_COLS = [ 
    # Constant: the same value (or empty) in every row
    "Customer Email", "Customer Password", "Product Description", "Product Status",
    # Mostly missing (more than 60%)
    "Order Zipcode",
    # Leakage: only known after shipping, so not available when predicting
    "Delivery Status", "Days for shipping (real)", "shipping date (DateOrders)", "Order Status",
    # IDs and personal details: no predictive value
    "Order Item Id", "Customer Id", "Order Customer Id", "Customer Fname", "Customer Lname",
    "Customer Street", "Product Image",
    # Duplicates: same information as another column
    "Category Id", "Product Category Id", "Department Id", "Order Item Cardprod Id",
    "Product Card Id", "Order Item Product Price", "Benefit per order", "Sales per customer",
    # Too many different locations: Order Region / Order Country keep the signal
    "Customer City", "Customer Zipcode", "Order City", "Order State", "Latitude", "Longitude",
    # Redundant: strongly overlap with the columns we keep (VIF check)
    "Product Name", "Order Item Total", "Customer Country", "Sales",
    "Days for shipment (scheduled)", "Market",
]

DATE_COL = "order date (DateOrders)"


def preprocess_data(df: pd.DataFrame, target_col: str = "Late_delivery_risk") -> pd.DataFrame:
    """
    Basic cleaning for the DataCo supply chain data.
    - trim column names
    - drop unwanted columns
    - turn the order date into month / weekday / hour
    - simple NA handling

    'Order Id' is kept for the grouped train/test split: remove it before training.
    Text columns are not encoded here.
    """
    # Tidy headers (rename returns a new DataFrame, so the caller's data is not changed)
    df = df.rename(columns=str.strip)

    # Drop unwanted columns; errors="ignore" skips any that are not present
    df = df.drop(columns=DROP_COLS, errors="ignore")

    # Models can't use a raw date, so split it into numeric parts
    if DATE_COL in df.columns:
        date = pd.to_datetime(df.pop(DATE_COL), format="%m/%d/%Y %H:%M")
        df["order_month"] = date.dt.month
        df["order_weekday"] = date.dt.dayofweek  # 0 = Monday, 6 = Sunday
        df["order_hour"] = date.dt.hour

    # Fill missing numbers with 0, but never the target: that would invent "on time" labels
    # Missing text values are left for the encoding step
    num_cols = df.select_dtypes(include="number").columns.difference([target_col])
    df[num_cols] = df[num_cols].fillna(0)

    # Keep the target as the last column (it is absent when predicting on new orders)
    if target_col in df.columns:
        df[target_col] = df.pop(target_col)

    return df
