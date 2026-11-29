import streamlit as st
import joblib
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

model = joblib.load("emotion_model.pkl")
tfidf_vectorizer = joblib.load("tfidf_vectorizer.pkl")

def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    words = text.split()
    words = [word for word in words if word not in ENGLISH_STOP_WORDS]
    return ' '.join(words)

st.title("Emotion Prediction System")
comment = st.text_area("Enter your comment")

if st.button("Predict Emotion"):
    if comment.strip():
        cleaned_comment = clean_text(comment)
        features = tfidf_vectorizer.transform([cleaned_comment])
        prediction = model.predict(features)
        st.success(f"Predicted Emotion: {prediction[0]}")
    else:
        st.warning("Please enter a comment.")
