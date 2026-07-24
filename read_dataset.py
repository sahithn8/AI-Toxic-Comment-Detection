import pandas as pd

# Read the dataset
data = pd.read_csv("dataset/train.csv")

print("=" * 50)
print("FIRST 5 ROWS")
print("=" * 50)
print(data.head())

print("\n" + "=" * 50)
print("DATASET INFORMATION")
print("=" * 50)
print(data.info())

print("\n" + "=" * 50)
print("COLUMN NAMES")
print("=" * 50)
print(data.columns)

print("\n" + "=" * 50)
print("DATASET SIZE")
print("=" * 50)
print(data.shape)