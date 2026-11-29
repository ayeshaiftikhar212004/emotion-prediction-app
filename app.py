import streamlit as st
import joblib

model = joblib.load("emotion_model.pkl")
tfidf_vectorizer = joblib.load("tfidf_vectorizer.pkl")

st.title("Emotion Prediction System")
st.write("Enter a comment to predict its emotion.")

comment = st.text_area("Your comment")

if st.button("Predict Emotion"):
    if comment.strip():
        cleaned_comment = comment.lower()
        features = tfidf_vectorizer.transform([cleaned_comment])
        prediction = model.predict(features)
        st.success(f"Predicted Emotion: {prediction[0]}")
    else:
        st.warning("Please enter a comment.")
