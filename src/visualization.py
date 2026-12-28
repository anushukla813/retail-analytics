
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import matplotlib.dates as mdates
from matplotlib.ticker import StrMethodFormatter


# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

df = pd.read_csv("data/cleaned_transactions.csv")

df["order_date"] = pd.to_datetime(df["order_date"])

print("Dataset loaded successfully!")
print(df.head())


# ==========================================
# STEP 2: MONTHLY REVENUE ANALYSIS
# ==========================================

monthly_revenue = (
    df.groupby(
        df["order_date"].dt.to_period("M")
    )["total_revenue"]
    .sum()
)

monthly_revenue.index = (
    monthly_revenue.index.to_timestamp()
)


# ==========================================
# STEP 3: STATIC MONTHLY REVENUE CHART
# ==========================================

plt.figure(figsize=(12, 6))

plt.plot(
    monthly_revenue.index,
    monthly_revenue.values,
    marker="o"
)

plt.title("Monthly Revenue Trend")
plt.xlabel("Order Month")
plt.ylabel("Total Revenue")

# Format date axis
plt.gca().xaxis.set_major_formatter(
    mdates.DateFormatter("%m-%Y")
)

plt.xticks(rotation=45)

# Display two decimal places
plt.gca().yaxis.set_major_formatter(
    StrMethodFormatter("{x:,.0f}")
)

plt.grid(True)
plt.tight_layout()

plt.savefig(
    "outputs/monthly_revenue.png",
    dpi=300
)

plt.show()
plt.close()


# ==========================================
# STEP 4: INTERACTIVE HTML CHART
# ==========================================

fig = px.line(
    x=monthly_revenue.index,
    y=monthly_revenue.values,
    markers=True,
    title="Interactive Monthly Revenue ",
    labels={
        "x": "Order Date",
        "y": "Total Revenue"
    }
)

fig.update_layout(
    xaxis_title="Order Date",
    yaxis_title="Total Revenue",
    hovermode="x unified"
)

# Format X-axis dates
fig.update_xaxes(
    tickformat="%b-%Y"
)

# Format Y-axis numbers
fig.update_yaxes(
    tickformat=",.2f"
)

# Configure tooltip
fig.update_traces(
    hovertemplate=
    "Date: %{x|%d-%b-%Y}<br>" +
    "Revenue: %{y:,.2f}<extra></extra>"
)

# Save as interactive HTML
fig.write_html(
    "outputs/monthly_revenue_interactive.html",
    include_plotlyjs=True
)

print("Interactive HTML chart created successfully!")


# ==========================================
# STEP 5: CATEGORY-WISE REVENUE
# ==========================================

category_revenue = (
    df.groupby("category")["total_revenue"]
    .sum()
    .sort_values(ascending=True)
)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=category_revenue.values,
    y=category_revenue.index,
    orient="h"
)

plt.title("Category-wise Revenue")
plt.xlabel("Total Revenue")
plt.ylabel("Product Category")

plt.gca().xaxis.set_major_formatter(
    StrMethodFormatter("{x:,.2f}")
)

plt.tight_layout()

plt.savefig(
    "outputs/category_revenue.png",
    dpi=300
)

plt.show()
plt.close()


# ==========================================
# STEP 6: TOP 10 CUSTOMERS
# ==========================================

top_customers = (
    df.groupby("customer_id")["total_revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=top_customers.values,
    y=top_customers.index,
    orient="h"
)

plt.title("Top 10 Customers by Revenue")
plt.xlabel("Total Revenue")
plt.ylabel("Customer ID")

plt.gca().xaxis.set_major_formatter(
    StrMethodFormatter("{x:,.2f}")
)

plt.tight_layout()

plt.savefig(
    "outputs/top_10_customers.png",
    dpi=300
)

plt.show()
plt.close()


# ==========================================
# STEP 7: REVENUE DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="total_revenue",
    bins=30,
    kde=True
)

plt.title("Revenue Distribution")
plt.xlabel("Total Revenue")
plt.ylabel("Frequency")

plt.gca().xaxis.set_major_formatter(
    StrMethodFormatter("{x:,.2f}")
)

plt.tight_layout()

plt.savefig(
    "outputs/revenue_distribution.png",
    dpi=300
)

plt.show()
plt.close()


# ==========================================
# STEP 8: QUANTITY VS REVENUE
# ==========================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="quantity",
    y="total_revenue"
)

plt.title("Quantity vs Revenue")
plt.xlabel("Quantity")
plt.ylabel("Total Revenue")

plt.gca().yaxis.set_major_formatter(
    StrMethodFormatter("{x:,.2f}")
)

plt.tight_layout()

plt.savefig(
    "outputs/quantity_vs_revenue.png",
    dpi=300
)

plt.show()
plt.close()


# ==========================================
# STEP 9: COUNTRY-WISE REVENUE
# ==========================================

country_revenue = (
    df.groupby("country")["total_revenue"]
    .sum()
    .sort_values(ascending=True)
)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=country_revenue.values,
    y=country_revenue.index,
    orient="h"
)

plt.title("Country-wise Revenue")
plt.xlabel("Total Revenue")
plt.ylabel("Country")

plt.gca().xaxis.set_major_formatter(
    StrMethodFormatter("{x:,.2f}")
)

plt.tight_layout()

plt.savefig(
    "outputs/country_revenue.png",
    dpi=300
)

plt.show()
plt.close()


# ==========================================
# PROJECT COMPLETION MESSAGE
# ==========================================

print("\n================================")
print("ALL VISUALIZATIONS GENERATED!")
print("================================")
print("Check the outputs folder.")
