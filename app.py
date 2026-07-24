import streamlit as st
import joblib

# Load saved model and vectorizer
model = joblib.load("saved_model/model.pkl")
vectorizer = joblib.load("saved_model/vectorizer.pkl")

# Page title
st.set_page_config(
    page_title="AI Toxic Comment Detector",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Toxic Comment Detection")
st.write("Enter a comment below and click **Predict**.")

# Text input
comment = st.text_area(
    "Enter Comment",
    height=150,
    placeholder="Type your comment here..."
)

# Predict button
if st.button("Predict"):

    if comment.strip() == "":
        st.warning("Please enter a comment.")
    else:
        comment_vector = vectorizer.transform([comment])
        prediction = model.predict(comment_vector)[0]

        if prediction == 1:
            st.error("🚫 Toxic Comment")
        else:
            st.success("✅ Non-Toxic Comment")