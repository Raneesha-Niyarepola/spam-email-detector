import streamlit as st
import pickle
import re

# Load model
model = pickle.load(open("spam_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

# Cleaning function


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text


st.title("📧 Spam Message Detector")

message = st.text_area("Enter your message:")

if st.button("Predict"):
    cleaned = clean_text(message)
    vectorized = tfidf.transform([cleaned])
    prediction = model.predict(vectorized)

    if prediction[0] == 1:
        st.error("🚨 This message is SPAM")
    else:
        st.success("✅ This message is HAM")
