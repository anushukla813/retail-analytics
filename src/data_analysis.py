import pandas as pd
import numpy as np

df = pd.read_csv("data/cleaned_transactions.csv")

df["order_date"] = pd.to_datetime(df["order_date"])

print("Dataset loaded successfully!")
print("Dataset shape: ", df.shape)

total_revenue = df["total_revenue"].sum()
total_orders = df["order_id"].nunique()

average_order_value = total_revenue/total_orders

highest_transaction = df.loc[
    df["total_revenue"].idxmax()
]

lowest_transaction = df.loc[
    df["total_revenue"].idxmin()
]

revenue_std = np.std(df["total_revenue"])

top_customers = (
    df.groupby("customer_id")["total_revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

df["month"] = df["order_date"].dt.to_period("M")

monthly_revenue = (
    df.groupby("month")["total_revenue"]
    .sum()
    .sort_index()
)

monthly_growth = monthly_revenue.pct_change() * 100

category_revenue = (
    df.groupby("category")["total_revenue"]
    .sum()
    .sort_values(ascending=False)
)

average_quantity = df["quantity"].mean()

country_revenue = (
    df.groupby("country")["total_revenue"]
    .sum()
    .sort_values(ascending=False)
)
print("========== Retail Business Analysis ==========")

print("1. Total Revenue: ")
print(round(total_revenue, 2))

print("------------------------------------------------")

print("2. Average Order Value: ")
print(round(average_order_value, 2))

print("------------------------------------------------")

print("3. Highest Revenue Transaction: ")
print(highest_transaction)

print("------------------------------------------------")

print("4. Lowest Revenue Transaction: ")
print(lowest_transaction)

print("------------------------------------------------")

print("5. Revenue Standard Deviation: ")
print(round(revenue_std, 2))

print("------------------------------------------------")

print("6. Top 10 Customers by Revenue: ")
print(top_customers)

print("------------------------------------------------")

print("7. Monthly Revenue: ")
print(monthly_revenue)

print("------------------------------------------------")

print("8. Monthly Revenue Growth (%): ")
print(monthly_growth.round(2))

print("------------------------------------------------")

print("9. Category-wise Revenue: ")
print(category_revenue)

print("------------------------------------------------")

print("10. Average Quantity per Transaction: ")
print(round(average_quantity, 2))

print("------------------------------------------------")

print("11. Country-wise Revenue: ")
print(country_revenue)

print("------------------------------------------------")

print("Analysis completed successfully!")
