
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from matplotlib.ticker import StrMethodFormatter


# ==========================================
# STEP 1: DEFINE PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "cleaned_transactions.csv"

OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# STEP 2: LOAD CLEANED DATASET
# ==========================================

def load_data():

    df = pd.read_csv(DATA_PATH)

    print("\nDataset loaded successfully!")

    print("Total records:", len(df))

    return df


# ==========================================
# STEP 3: PREPARE DAILY SALES DATA
# ==========================================

def prepare_sales_data(df):

    # Convert order_date into datetime format

    df["order_date"] = pd.to_datetime(
        df["order_date"]
    )

    # Convert total_revenue into numeric format

    df["total_revenue"] = pd.to_numeric(
        df["total_revenue"]
        
    )

    # Remove invalid records

    df = df.dropna(
        subset=["order_date", "total_revenue"]
    )

    # Sort records by date

    df = df.sort_values("order_date")

    # Group revenue by date

    daily_sales = (
        df.groupby("order_date")["total_revenue"]
        .sum()
        .sort_index()
    )

    # Include dates without transactions

    daily_sales = daily_sales.resample("D").sum()

    if daily_sales.empty:
        raise ValueError(
            "No valid daily sales data available."
        )

    print("\nDaily sales data prepared successfully!")

    print("Total days:", len(daily_sales))

    print("\nFirst five daily sales records:")

    print(daily_sales.head())

    return daily_sales


# ==========================================
# STEP 4: TRAIN AND TEST THE MODEL
# ==========================================

def train_model(daily_sales):

    # Create sequential day numbers

    X = np.arange(
        len(daily_sales)
    ).reshape(-1, 1)

    # Target variable: daily revenue

    y = daily_sales.values

    # Chronological 80:20 split

    split_index = int(len(daily_sales) * 0.80)

    # Separate training data

    X_train = X[:split_index]

    y_train = y[:split_index]

    # Separate testing data

    X_test = X[split_index:]

    y_test = y[split_index:]

    # Create Linear Regression model

    model = LinearRegression()

    # Train model

    model.fit(X_train, y_train)

    print("\nModel trained successfully!")

    print("Training records:", len(X_train))

    print("Testing records:", len(X_test))

    # Predict test data

    y_pred = model.predict(X_test)

    return model, X_test, y_test, y_pred


# ==========================================
# STEP 5: EVALUATE MODEL PERFORMANCE
# ==========================================

def evaluate_model(y_test, y_pred):

    # Calculate Mean Absolute Error

    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    # Calculate Root Mean Squared Error

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    print("\n===================================")

    print("       MODEL EVALUATION")

    print("===================================")

    print(f"Mean Absolute Error (MAE): {mae:,.2f}")

    print(f"Root Mean Squared Error (RMSE): {rmse:,.2f}")

    return mae, rmse


# ==========================================
# STEP 6: PREDICT FUTURE SALES
# ==========================================

def predict_future_sales(daily_sales):

    # Use all available historical data
    # to train the final forecasting model

    X = np.arange(
        len(daily_sales)
    ).reshape(-1, 1)

    y = daily_sales.values

    final_model = LinearRegression()

    final_model.fit(X, y)

    # Number of days to predict

    future_days = 30

    # Create future day numbers

    future_X = np.arange(
        len(daily_sales),
        len(daily_sales) + future_days
    ).reshape(-1, 1)

    # Predict future revenue

    future_predictions = final_model.predict(
        future_X
    )

    # Sales revenue cannot be negative

    future_predictions = np.maximum(
        future_predictions, 0
    )

    # Generate future dates

    future_dates = pd.date_range(
        start=daily_sales.index.max() + pd.Timedelta(days=1),
        periods=future_days,
        freq="D"
    )

    # Create prediction DataFrame

    future_df = pd.DataFrame({

        "Date": future_dates,

        "Predicted_Sales": future_predictions

    })

    # Format prediction output

    future_df["Predicted_Sales"] = (
        future_df["Predicted_Sales"].round(2)
    )

    print("\n===================================")

    print("     NEXT 30 DAYS SALES FORECAST")

    print("===================================")

    print(
        future_df.to_string(index=False)
    )

    # Save future predictions

    future_df.to_csv(
        OUTPUT_DIR / "future_sales_predictions.csv",
        index=False
    )

    print("\nFuture predictions saved successfully!")

    return future_df


# ==========================================
# STEP 7: VISUALIZE SALES PREDICTIONS
# ==========================================

def plot_predictions(
    daily_sales,
    y_test,
    y_pred,
    future_df
):

    # Get testing dates

    test_dates = daily_sales.index[
        len(daily_sales) - len(y_test):
    ]

    # Create chart

    plt.figure(figsize=(14, 7))

    # Plot historical sales

    plt.plot(
        daily_sales.index,
        daily_sales.values,
        label="Historical Sales",
        color="blue",
        alpha=0.6
    )

    # Plot actual testing sales

    plt.plot(
        test_dates,
        y_test,
        label="Actual Test Sales",
        color="green",
        marker="o"
    )

    # Plot predicted testing sales

    plt.plot(
        test_dates,
        y_pred,
        label="Predicted Test Sales",
        color="orange",
        linestyle="--",
        marker="o"
    )

    # Plot future sales forecast

    plt.plot(
        future_df["Date"],
        future_df["Predicted_Sales"],
        label="Next 30 Days Forecast",
        color="red",
        linestyle=":",
        marker="."
    )

    # Chart title

    plt.title(
        "Retail Sales Prediction and Future Forecast"
    )

    # Axis labels

    plt.xlabel("Date")

    plt.ylabel("Sales Revenue")

    # Format date axis

    plt.gca().xaxis.set_major_formatter(
        mdates.DateFormatter("%d-%b-%Y")
    )

    # Rotate date labels

    plt.xticks(rotation=45)

    # Format revenue to two decimal places

    plt.gca().yaxis.set_major_formatter(
        StrMethodFormatter("{x:,.2f}")
    )

    # Display legend

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    # Save prediction chart

    chart_path = OUTPUT_DIR / "sales_prediction.png"

    plt.savefig(
        chart_path,
        dpi=300
    )

    plt.show()

    plt.close()

    print("\nPrediction chart saved successfully!")


# ==========================================
# STEP 8: MAIN FUNCTION
# ==========================================

def main():

    print("\n===================================")

    print("     RETAIL SALES PREDICTION")

    print("===================================")

    # Load dataset

    df = load_data()

    # Prepare daily sales data

    daily_sales = prepare_sales_data(df)

    # Check whether sufficient data exists

    if len(daily_sales) < 10:

        raise ValueError(
            "Not enough daily records. "
            "At least 10 days of data are required."
        )

    # Train and test model

    model, X_test, y_test, y_pred = train_model(
        daily_sales
    )

    # Evaluate model

    evaluate_model(
        y_test,
        y_pred
    )

    # Predict future sales

    future_df = predict_future_sales(
        daily_sales
    )

    # Generate prediction chart

    plot_predictions(
        daily_sales,
        y_test,
        y_pred,
        future_df
    )

    print("\n===================================")

    print("     PREDICTION COMPLETED")

    print("===================================")


# ==========================================
# STEP 9: EXECUTE PROGRAM
# ==========================================

if __name__ == "__main__":

    main()
