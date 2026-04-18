import streamlit as st
import joblib

from utils import clean_text


# =========================
# Load Model
# =========================

model = joblib.load("models/sentiment_model.joblib")


# =========================
# UI
# =========================

st.set_page_config(page_title="SentimentScope")

st.title("SentimentScope NLP App")

st.write("Enter a student review to predict sentiment.")


text = st.text_area("Enter Review")


if st.button("Predict"):
    if text.strip() != "":
        cleaned_text = clean_text(text)

        prediction = model.predict([cleaned_text])[0]

        probability = model.predict_proba([cleaned_text])[0]

        st.write("Cleaned Text:", cleaned_text)

        if prediction == 1:
            st.success("Positive Sentiment")

            st.write("Confidence:", probability[1])

        else:
            st.error("Negative Sentiment")

            st.write("Confidence:", probability[0])

    else:
        st.warning("Please enter text")
