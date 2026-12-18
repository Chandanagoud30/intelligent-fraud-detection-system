
import pandas as pd

# Load credit card transaction data
df = pd.read_csv("data/raw/creditcard.csv")

print("Dataset shape:")
print(df.shape)

print("\nFirst 5 records:")
print(df.head())

print("\nFraud distribution:")
print(df["Class"].value_counts())

print("\nMissing values:")
print(df.isnull().sum().sum())
