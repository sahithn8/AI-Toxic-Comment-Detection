import pandas as pd

# Read the dataset
data = pd.read_csv("dataset/train.csv")

print("=" * 50)
print("DATASET SUMMARY")
print("=" * 50)

# Total rows and columns
print("\nDataset Shape:")
print(data.shape)

# Column names
print("\nColumns:")
print(data.columns.tolist())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Count toxic and non-toxic comments
print("\nToxic Comment Count:")
print(data["toxic"].value_counts())