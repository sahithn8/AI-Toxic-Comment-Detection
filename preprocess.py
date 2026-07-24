import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv("dataset/train.csv")

# Show first 5 rows
print("\nFirst 5 Rows:")
print(data.head())

# Features (comments)
X = data["comment"]

# Labels (0 = Non-toxic, 1 = Toxic)
y = data["toxic"]

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))