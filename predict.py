import joblib

# ==============================
# Load Saved Model
# ==============================
model = joblib.load("saved_model/model.pkl")
vectorizer = joblib.load("saved_model/vectorizer.pkl")

print("=" * 50)
print("AI Toxic Comment Detector")
print("=" * 50)

while True:
    comment = input("\nEnter a comment (or type 'exit' to quit): ")

    if comment.lower() == "exit":
        print("\nThank you for using the AI Toxic Comment Detector!")
        break

    # Convert text into numbers
    comment_vector = vectorizer.transform([comment])

    # Predict
    prediction = model.predict(comment_vector)[0]

    if prediction == 1:
        print("Prediction : 🚫 Toxic Comment")
    else:
        print("Prediction : ✅ Non-Toxic Comment")