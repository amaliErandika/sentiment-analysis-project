# train.py

import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
import xgboost as xgb
import joblib

# Download NLTK stopwords
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

# Load datasets
try:
    amazon_df = pd.read_csv('amazon.csv')
    ebay_df = pd.read_csv('ebay_reviews.csv')
    flipkart_df = pd.read_csv('Flipkart.csv')
except FileNotFoundError as e:
    print(f"Error loading file: {e}")
    print("Ensure 'amazon.csv', 'ebay_reviews.csv', and 'Flipkart.csv' are in the same directory.")
    raise

# Rename columns
amazon_df = amazon_df.rename(columns={'review_content': 'review_content', 'rating': 'rating'})
ebay_df = ebay_df.rename(columns={'review content': 'review_content', 'rating': 'rating'})
flipkart_df = flipkart_df.rename(columns={'Review': 'review_content', 'Rate': 'rating'})

# Select common columns
common_columns = ['review_content', 'rating']
amazon_df = amazon_df[common_columns].dropna()
ebay_df = ebay_df[common_columns].dropna()
flipkart_df = flipkart_df[common_columns].dropna()

# Combine datasets
combined_df = pd.concat([amazon_df, ebay_df, flipkart_df], ignore_index=True)

# Convert rating to numeric
combined_df['rating'] = pd.to_numeric(combined_df['rating'], errors='coerce')
combined_df = combined_df.dropna(subset=['rating'])

# Text preprocessing
def preprocess_text(text):
    text = str(text).lower()
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

combined_df['cleaned_review'] = combined_df['review_content'].apply(preprocess_text)

# Derive sentiment labels
combined_df['sentiment_label'] = combined_df['rating'].apply(lambda x: 1 if x >= 4 else 0)
y = combined_df['sentiment_label']

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(combined_df['cleaned_review'])

# Train-test split
np.random.seed(42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train XGBoost model
model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)
precision = precision_score(y_test, predictions, average='binary')
recall = recall_score(y_test, predictions, average='binary')
f1 = f1_score(y_test, predictions, average='binary')
print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1-Score: {f1:.4f}")

# Save model and vectorizer
joblib.dump(model, 'xgb_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
print("Model and vectorizer saved as 'xgb_model.pkl' and 'tfidf_vectorizer.pkl'.")