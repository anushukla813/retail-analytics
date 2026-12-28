import pandas as pd

df = pd.read_csv("data/cleaned_transactions.csv")

print("First Five Records: ")
print(df.head())

print("Columns Names: ")
print(df.columns.tolist())

print("Dataset Shape: ")
print(df.shape)
