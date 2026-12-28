
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path


def generate_category_heatmap():

    project_dir = Path(__file__).resolve().parent.parent

    data_path = project_dir / "data" / "cleaned_transactions.csv"
  

    df = pd.read_csv(data_path)

    category_data = df.groupby("category")["total_revenue"].sum()

    heatmap_data = category_data.to_frame(
        name="Total Revenue"
    )

    plt.figure(figsize=(9, 6))

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        linewidths=0.5,
        cbar_kws={"label": "Total Revenue"}
    )


    plt.title(
        "Category-wise Revenue Heatmap",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Revenue")
    plt.ylabel("Product Category")

    plt.tight_layout()


    plt.savefig(
    "outputs/categorywise_heatmap.png",
    dpi=300
)
    plt.show()
    



if __name__ == "__main__":
    generate_category_heatmap()
