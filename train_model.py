import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ==========================================
# Create saved_model folder if it doesn't exist
# ==========================================
os.makedirs("saved_model", exist_ok=True)

# ==========================================
# Load Dataset
# ==========================================
data = pd.read_csv("dataset/train.csv")

# Features and Labels
X = data["comment"]
y = data["toxic"]

# ==========================================
# Split Dataset
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# Convert Text into Numbers
# ==========================================
vectorizer = TfidfVectorizer()

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# ==========================================
# Create Model
# ==========================================
model = LogisticRegression()

# ==========================================
# Train Model
# ==========================================
model.fit(X_train, y_train)

# ==========================================
# Predict
# ==========================================
predictions = model.predict(X_test)

# ==========================================
# Accuracy
# ==========================================
accuracy = accuracy_score(y_test, predictions)

print("=" * 50)
print("MODEL TRAINED SUCCESSFULLY")
print("=" * 50)

print(f"Accuracy : {accuracy * 100:.2f}%")

print("\nClassification Report")
print(classification_report(y_test, predictions))

# ==========================================
# Save Model
# ==========================================
joblib.dump(model, "saved_model/model.pkl")
joblib.dump(vectorizer, "saved_model/vectorizer.pkl")

print("\nModel Saved Successfully!")
print("saved_model/model.pkl")
print("saved_model/vectorizer.pkl")