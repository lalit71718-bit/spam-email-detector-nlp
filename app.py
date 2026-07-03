import os
import joblib
import pandas as pd
import streamlit as st
from datetime import datetime

from nlp_utils import detect_phishing_keywords
from gmail_utils import (
    get_gmail_login_url,
    exchange_code_for_credentials,
    fetch_latest_gmail_emails
)

st.set_page_config(
    page_title="Spam Email Detector",
    page_icon="📧",
    layout="wide"
)

MODEL_PATH = "models/spam_model.pkl"
METRICS_PATH = "models/metrics.pkl"
HISTORY_PATH = "email_history.csv"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    return joblib.load(METRICS_PATH)


st.title("📧 Spam Email Detector with NLP")
st.write(
    "This app uses Natural Language Processing and Machine Learning "
    "to classify email/message text as Spam or Ham."
)

if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Please run python train.py first.")
    st.stop()

model = load_model()

if os.path.exists(METRICS_PATH):
    metrics = load_metrics()
else:
    metrics = None


# Sidebar
st.sidebar.title("📌 Project Info")
st.sidebar.write("**Project:** Spam Email Detector")
st.sidebar.write("**NLP:** Cleaning, Stopwords, Stemming, TF-IDF")
st.sidebar.write("**ML Models:** Logistic Regression, Naive Bayes, Random Forest")
st.sidebar.write("**Deployment:** Streamlit")

if metrics:
    st.sidebar.write("**Best Model:**", metrics["best_model"])
    st.sidebar.write(
        "**Accuracy:**",
        round(metrics["best_model_metrics"]["accuracy"] * 100, 2),
        "%"
    )

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔍 Check Email",
    "📊 Model Performance",
    "🕘 Email History",
    "📬 Gmail Check",
    "ℹ️ About Project"
])

with tab1:
    st.subheader("Paste Email or Message Text")

    email_text = st.text_area(
        "Enter email/message text here",
        height=220,
        placeholder="Example: Congratulations! You won a free iPhone. Click here to claim now!"
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        check_button = st.button("Check Email", use_container_width=True)

    with col2:
        clear_history_button = st.button("Clear History", use_container_width=True)

    if clear_history_button:
        if os.path.exists(HISTORY_PATH):
            os.remove(HISTORY_PATH)
            st.success("Email history cleared successfully.")
        else:
            st.info("No history found.")

    if check_button:
        if email_text.strip() == "":
            st.warning("Please enter email text first.")
        else:
            prediction = model.predict([email_text])[0]
            probability = model.predict_proba([email_text])[0]

            ham_probability = probability[0] * 100
            spam_probability = probability[1] * 100

            risk_level, phishing_score, found_keywords, link_count = detect_phishing_keywords(email_text)

            st.divider()

            if prediction == 1:
                st.error("🚨 Spam Email Detected")
                result_text = "Spam"
            else:
                st.success("✅ Legit Email / Ham")
                result_text = "Ham"

            st.subheader("Prediction Confidence")

            col_a, col_b = st.columns(2)

            with col_a:
                st.metric("Spam Probability", f"{spam_probability:.2f}%")
                st.progress(int(spam_probability))

            with col_b:
                st.metric("Ham Probability", f"{ham_probability:.2f}%")
                st.progress(int(ham_probability))

            st.subheader("Phishing Risk Check")

            if risk_level == "High":
                st.error(f"High phishing risk detected: {phishing_score}%")
            elif risk_level == "Medium":
                st.warning(f"Medium phishing risk detected: {phishing_score}%")
            else:
                st.success(f"Low phishing risk: {phishing_score}%")

            st.write("Links found:", link_count)

            if found_keywords:
                st.write("Risky keywords found:")
                st.write(", ".join(found_keywords))
            else:
                st.write("No major phishing keywords found.")

            history_data = {
                "date_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "email_text": email_text,
                "prediction": result_text,
                "spam_probability": round(spam_probability, 2),
                "ham_probability": round(ham_probability, 2),
                "phishing_risk": risk_level,
                "phishing_score": phishing_score
            }

            if os.path.exists(HISTORY_PATH):
                history_df = pd.read_csv(HISTORY_PATH)
                history_df = pd.concat(
                    [history_df, pd.DataFrame([history_data])],
                    ignore_index=True
                )
            else:
                history_df = pd.DataFrame([history_data])

            history_df.to_csv(HISTORY_PATH, index=False)


with tab2:
    st.subheader("Model Performance")

    if metrics:
        dataset_summary = metrics["dataset_summary"]
        best_metrics = metrics["best_model_metrics"]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Messages", dataset_summary["total"])
        col2.metric("Ham", dataset_summary["ham"])
        col3.metric("Spam", dataset_summary["spam"])
        col4.metric("Spam %", f"{dataset_summary['spam_percentage']}%")

        st.divider()

        st.write("### Best Model")
        st.success(metrics["best_model"])

        col_a, col_b, col_c, col_d = st.columns(4)

        col_a.metric("Accuracy", f"{best_metrics['accuracy'] * 100:.2f}%")
        col_b.metric("Precision", f"{best_metrics['precision'] * 100:.2f}%")
        col_c.metric("Recall", f"{best_metrics['recall'] * 100:.2f}%")
        col_d.metric("F1 Score", f"{best_metrics['f1_score'] * 100:.2f}%")

        st.write("### Model Comparison")

        comparison_rows = []

        for model_name, result in metrics["all_model_results"].items():
            comparison_rows.append({
                "Model": model_name,
                "Accuracy": round(result["accuracy"] * 100, 2),
                "Precision": round(result["precision"] * 100, 2),
                "Recall": round(result["recall"] * 100, 2),
                "F1 Score": round(result["f1_score"] * 100, 2)
            })

        comparison_df = pd.DataFrame(comparison_rows)
        st.dataframe(comparison_df, use_container_width=True)

        st.write("### Confusion Matrix of Best Model")

        cm = best_metrics["confusion_matrix"]

        cm_df = pd.DataFrame(
            cm,
            index=["Actual Ham", "Actual Spam"],
            columns=["Predicted Ham", "Predicted Spam"]
        )

        st.dataframe(cm_df, use_container_width=True)

    else:
        st.warning("Metrics file not found. Please run python train.py first.")


with tab3:
    st.subheader("Email Checking History")

    if os.path.exists(HISTORY_PATH):
        history_df = pd.read_csv(HISTORY_PATH)
        st.dataframe(history_df.tail(20), use_container_width=True)
    else:
        st.info("No email history found yet.")


with tab4:
    st.subheader("📬 Check Latest Gmail Emails")

    st.write(
        "This feature reads your latest Gmail inbox emails and predicts "
        "whether each email is Spam or Ham."
    )

    email_count = st.slider(
        "How many latest emails do you want to check?",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button("Connect Gmail and Check Emails", use_container_width=True):
        try:
            gmail_emails = fetch_latest_gmail_emails(max_results=email_count)

            if len(gmail_emails) == 0:
                st.info("No emails found in your inbox.")
            else:
                gmail_results = []

                for email in gmail_emails:
                    text_for_prediction = email["combined_text"]

                    prediction = model.predict([text_for_prediction])[0]
                    probability = model.predict_proba([text_for_prediction])[0]

                    ham_probability = probability[0] * 100
                    spam_probability = probability[1] * 100

                    risk_level, phishing_score, found_keywords, link_count = detect_phishing_keywords(
                        text_for_prediction
                    )

                    result_text = "Spam" if prediction == 1 else "Ham"

                    gmail_results.append({
                        "Subject": email["subject"],
                        "Sender": email["sender"],
                        "Date": email["date"],
                        "Prediction": result_text,
                        "Spam Probability": round(spam_probability, 2),
                        "Ham Probability": round(ham_probability, 2),
                        "Phishing Risk": risk_level,
                        "Phishing Score": phishing_score,
                        "Links Found": link_count,
                        "Snippet": email["snippet"]
                    })

                gmail_df = pd.DataFrame(gmail_results)

                st.success("Gmail emails checked successfully.")
                st.dataframe(gmail_df, use_container_width=True)

        except FileNotFoundError as e:
            st.error(str(e))

        except Exception as e:
            st.error("Something went wrong while connecting to Gmail.")
            st.write(e)

with tab5:
    st.subheader("About This Project")

    st.write("""
    This project is an AI-based Spam Email Detector built using Natural Language Processing
    and Machine Learning.

    The system takes raw email or message text as input and predicts whether it is Spam or Ham.
    It also shows spam probability, ham probability, model performance, and a simple phishing warning.
    """)

    st.write("### Technologies Used")

    st.write("""
    - Python
    - Pandas
    - NumPy
    - NLTK
    - Scikit-learn
    - TF-IDF Vectorizer
    - Logistic Regression
    - Multinomial Naive Bayes
    - Random Forest
    - Streamlit
    """)

    st.write("### NLP Steps")

    st.write("""
    1. Lowercase conversion
    2. Link and email removal
    3. Punctuation removal
    4. Tokenization
    5. Stopword removal
    6. Stemming
    7. TF-IDF vectorization
    """)

    st.write("### Note")

    st.info(
        "The spam detection is ML-based. The phishing detection is a simple rule-based keyword warning."
    )    