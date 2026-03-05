import streamlit as st
import joblib
import pandas as pd
import re
import string

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="wide"
)

# -----------------------------
# Load Model and Vectorizer
# -----------------------------
model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# -----------------------------
# Sidebar Information
# -----------------------------
st.sidebar.title("📊 Model Information")
st.sidebar.write("Algorithm: Support Vector Machine (LinearSVC)")
st.sidebar.write("Vectorization: TF-IDF")
st.sidebar.write("Training Data Size: 44,898 articles")
st.sidebar.write("Model Accuracy: 99.41%")
st.sidebar.write("Models Compared: Logistic Regression, Naive Bayes, SVM")

# -----------------------------
# Text Cleaning Function
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text

# -----------------------------
# Main Title
# -----------------------------
st.title("📰 Fake News Detection System")
st.markdown("### NLP-Based News Classification using Machine Learning")

st.write(
    "This system classifies news articles as **Real** or **Fake** "
    "using TF-IDF vectorization and Support Vector Machine."
)

st.divider()

# -----------------------------
# Single Prediction Section
# -----------------------------
st.subheader("🔍 Single News Prediction")

input_text = st.text_area("Enter News Text:")

if st.button("Predict"):
    if input_text.strip() != "":
        cleaned = clean_text(input_text)
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)[0]

        if prediction == 1:
            st.success("✅ Real News")
        else:
            st.error("❌ Fake News")
    else:
        st.warning("Please enter some text.")

st.divider()

# -----------------------------
# Batch Prediction Section
# -----------------------------
st.subheader("📂 Batch Prediction (CSV Upload)")

uploaded_file = st.file_uploader(
    "Upload CSV file with 'text' column",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    if "text" in df.columns:
        cleaned_texts = df["text"].astype(str).apply(clean_text)
        vec = vectorizer.transform(cleaned_texts)
        df["Prediction"] = model.predict(vec)
        df["Prediction"] = df["Prediction"].map({1: "Real", 0: "Fake"})

        st.success("Batch prediction completed!")
        st.write(df.head())

        st.download_button(
            label="Download Results",
            data=df.to_csv(index=False),
            file_name="prediction_results.csv",
            mime="text/csv"
        )
    else:
        st.error("CSV must contain a column named 'text'.")

st.divider()

st.markdown("Built using Python, Scikit-learn, and Streamlit.")