import streamlit as st
import pandas as pd
import joblib
from preprocess import preprocess_text, Word2VecVectorizer
# Load the trained model
pipeline = joblib.load("customer complaint1.pkl")


st.set_page_config(page_title="Customer Complaint Classifier", page_icon="📞")
st.title("TeleCo Customer Complaint 📞")
# Define the Streamlit app

st.header("Enter a customer complaint narrative:")

user_input = st.text_area("Complaint Narrative:", height=200)

if st.button("Classify Complaint"):
        if user_input.strip() == "":
            st.warning("Please enter a complaint narrative.")
        else:
            # Predict the category and probabilities
            predicted_category = pipeline.predict([user_input])[0]
            probability = pipeline.predict_proba([user_input])[0]

            # Display the results
            st.subheader("Predicted Category:")
            st.write(predicted_category)

            st.subheader("Category Probabilities:")
            for category, proba in zip(pipeline.classes_, probability):
                st.write(f"{category:<21} : {proba*100:.1f}%")    