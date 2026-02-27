# 📞 Customer Complaint Classification (NLP)

A machine learning–powered Streamlit web application that classifies telecom customer complaint narratives into predefined categories using Natural Language Processing (NLP).

This project demonstrates an end-to-end NLP pipeline: text preprocessing, vectorization using Word2Vec, model inference, and interactive deployment with Streamlit.

---

## 🚀 Project Overview

Customer complaint data is often unstructured and difficult to analyze at scale.  
This application allows users to input free-text complaint narratives and instantly receive:

- A predicted complaint category
- Probability scores for all categories

The goal is to showcase practical NLP techniques applied to a real-world business problem.

---

## 🧠 Machine Learning Pipeline

1. **Text Preprocessing**

   - Tokenization
   - Stopword removal
   - Lemmatization (NLTK WordNet)

2. **Feature Engineering**

   - Custom `Word2VecVectorizer` built using Gensim
   - Sentence vectors created by averaging word embeddings

3. **Model Inference**

   - Pretrained scikit-learn classifier
   - Pipeline serialized using `joblib`

4. **Deployment**
   - Interactive web UI built with Streamlit

---

## 🖥️ Application Interface

- Text input for complaint narrative
- One-click classification
- Display of predicted category and confidence scores

---

## 🛠️ Tech Stack

- **Python**
- **Streamlit**
- **scikit-learn**
- **Gensim (Word2Vec)**
- **NLTK**
- **NumPy / Pandas**
- **Joblib**

---

## ⚙️ Setup & Run Instructions

### 1️⃣ Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/customer-complaint-classifier.git
cd customer-complaint-classifier
```

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Download nltk

```bash
-import nltk
-nltk.download('wordnet')
-nltk.download('omw-1.4')
```

### 4️⃣ Run the Streamlit

```bash
-pip install streamlit
```

## 📁 Project Structure

```text
NLP/
├── UI.py                   # Streamlit application
├── preprocess.py           # Custom preprocessing & Word2Vec vectorizer
├── customer complaint.pkl  # Trained ML pipeline
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
└── .gitignore              # Ignore unnecessary files for Git
```
