import pandas as pd

df = pd.read_csv("data/retail_transactions.csv")

print("First Five Record: ")
print(df.tail(10))

print("Dataset Information: ")
df.info()

print("Statistical Summary: ")
print(df.describe())

print("Dataset Shape: ")
print(df.shape)

print("Missing Values: ")
print(df.isnull().sum())

print("Duplicate Records: ")
print(df.duplicated().sum())