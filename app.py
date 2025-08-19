# app.py

import streamlit as st
import pandas as pd
import joblib
import nltk
from nltk.corpus import stopwords
import os

# Download NLTK stopwords
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

# Streamlit app title and description
st.title("E-Commerce Sentiment Analysis")
st.write("""
This app predicts whether an e-commerce review is positive or negative.
Enter a review in the text box below, and click 'Predict' to see the result.
""")

# Load the trained model and vectorizer
try:
    model = joblib.load('xgb_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    st.write("Model and vectorizer loaded successfully.")
except FileNotFoundError as e:
    st.error(f"Error: Could not find model or vectorizer files: {e}")
    st.error("Ensure 'xgb_model.pkl' and 'tfidf_vectorizer.pkl' are in the same directory as app.py.")
    st.stop()
except Exception as e:
    st.error(f"Error loading model or vectorizer: {e}")
    st.error("This may be due to incompatible library versions or a corrupted pickle file.")
    st.error("Try installing xgboost==3.0.4 and ensure Python 3.11 compatibility.")
    st.stop()

# Text preprocessing function (matches training script)
def preprocess_text(text):
    text = str(text).lower()
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

# User input
review_text = st.text_area("Enter your review:", height=150)

# Predict button
if st.button("Predict"):
    if review_text.strip() == "":
        st.warning("Please enter a review text.")
    else:
        # Preprocess the input
        cleaned_review = preprocess_text(review_text)
        
        # Transform the input using the loaded vectorizer
        try:
            review_vector = vectorizer.transform([cleaned_review])
        except Exception as e:
            st.error(f"Error transforming review text: {e}")
            st.stop()
        
        # Predict sentiment
        try:
            prediction = model.predict(review_vector)[0]
            sentiment = "Positive" if prediction == 1 else "Negative"
            st.success(f"Predicted Sentiment: **{sentiment}**")
        except Exception as e:
            st.error(f"Error predicting sentiment: {e}")
            st.stop()
else:
    st.info("Enter a review and click 'Predict' to see the sentiment.")

