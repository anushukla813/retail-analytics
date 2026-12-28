import pandas as pd

df = pd.read_csv("data/retail_transactions.csv")
print("Original dataset shape: ",df.shape)

df = df.drop_duplicates()
df["quantity"] = pd.to_numeric(
    df["quantity"],errors="coerce"
)

df["unit_price"] = pd.to_numeric(
    df["unit_price"],errors="coerce"
)

df["marketing_cost"] = pd.to_numeric(
    df["marketing_cost"], errors="coerce"
)

df["order_date"] = pd.to_datetime(
    df["order_date"],errors="coerce"
)

required_columns = [
    "order_id",
    "customer_id",
    "product",
    "category",
    "quantity",
    "unit_price",
    "order_date",
    "country"
]

df = df.dropna(subset=required_columns)

df = df[
    (df["quantity"] > 0) & (df["unit_price"] > 0)
]

median_cost = df["marketing_cost"].median()

df["marketing_cost"] = df["marketing_cost"].fillna(median_cost)

df["total_revenue"] = (df["quantity"] * df["unit_price"])

print("==========Cleaning Results============")

print("Cleaned Dataset Shape: ")
print(df.shape)

print("Missing Values: ")
print(df.isnull().sum())

print("Duplicated Records: ")
print(df.duplicated().sum())

print("Invalid Quantities: ")
print((df["quantity"]<= 0).sum())

print("Invalid Unit Price: ")
print((df["unit_price"]<=0).sum())

print("First Five Cleaned Records: ")
print(df.head())

df.to_csv(
    "data/cleaned_transactions.csv",index=False
)

print("Cleaned dataset saved successfully!")
    