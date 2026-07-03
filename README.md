# Spam Email Detector with NLP and Machine Learning

## Live Demo

Hugging Face Space: https://lalit717-1-spam-email-detector-nlp.hf.space/

## Project Overview

This project is an AI-based Spam Email Detector that classifies email or message text as **Spam** or **Ham** using Natural Language Processing and Machine Learning.

The app allows users to paste any email text and get an instant prediction along with spam probability, ham probability, phishing risk warning, model performance, and Gmail inbox email checking through Gmail API integration.

---

## Features

- Spam/Ham email classification
- Text cleaning and preprocessing
- Tokenization
- Stopword removal
- Stemming
- TF-IDF vectorization
- Logistic Regression model
- Multinomial Naive Bayes model
- Random Forest Classifier model
- Best model selection using F1 score
- Spam probability percentage
- Ham probability percentage
- Model performance dashboard
- Confusion matrix display
- Email history saving
- Basic phishing keyword warning
- Gmail API integration to check latest inbox emails
- Streamlit web interface
- Deployed on Hugging Face Spaces

---

## Technologies Used

- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Streamlit
- Joblib
- Gmail API
- Docker
- Hugging Face Spaces

---

## Dataset

The project uses the **SMS Spam Collection Dataset**.

The dataset contains two main columns:

- `v1`: Label
- `v2`: Message text

Labels:

- `ham` = 0
- `spam` = 1

After cleaning and removing duplicates, the final dataset contains:

- Total messages: 5169
- Ham messages: 4516
- Spam messages: 653
- Spam percentage: 12.63%

---

## NLP Preprocessing Steps

The following NLP steps are used:

1. Convert text to lowercase
2. Remove links and email addresses
3. Remove punctuation and numbers
4. Tokenize text into words
5. Remove stopwords
6. Apply stemming
7. Convert text into numerical features using TF-IDF

Example:

```text
Congratulations!!! You WON ₹50,000... CLICK NOW!!!
```

Cleaned text:

```text
congratul won click
```

---

## Machine Learning Models Used

Three machine learning models were trained and compared:

1. Logistic Regression
2. Multinomial Naive Bayes
3. Random Forest Classifier

The best model was selected based on F1 score.

Final selected model:

```text
Random Forest Classifier
```

---

## Model Performance

### Logistic Regression

- Accuracy: 96.61%
- Precision: 82.88%
- Recall: 92.37%
- F1 Score: 87.36%

### Multinomial Naive Bayes

- Accuracy: 96.32%
- Precision: 97.94%
- Recall: 72.52%
- F1 Score: 83.33%

### Random Forest Classifier

- Accuracy: 98.16%
- Precision: 94.44%
- Recall: 90.84%
- F1 Score: 92.61%

The **Random Forest Classifier** performed the best and was saved as the final model.

---

## Confusion Matrix

Confusion Matrix of the best model:

| Actual / Predicted | Predicted Ham | Predicted Spam |
|---|---:|---:|
| Actual Ham | 896 | 7 |
| Actual Spam | 12 | 119 |

Explanation:

- 896 Ham messages were correctly predicted as Ham
- 119 Spam messages were correctly predicted as Spam
- 7 Ham messages were wrongly predicted as Spam
- 12 Spam messages were wrongly predicted as Ham

---

## Screenshots

### App Home Page

![App Home Page](screenshots/Screenshot%202026-07-03%20111322.png)

### Spam Email Prediction

![Spam Email Prediction](screenshots/Screenshot%202026-07-03%20111343.png)

### Ham Email Prediction

![Ham Email Prediction](screenshots/Screenshot%202026-07-03%20111408.png)

### Phishing Risk Warning

![Phishing Risk Warning](screenshots/Screenshot%202026-07-03%20111422.png)

### Model Performance Dashboard

![Model Performance](screenshots/Screenshot%202026-07-03%20111530.png)

### Email History

![Email History](screenshots/Screenshot%202026-07-03%20111650.png)

### Gmail API Integration

![Gmail API Integration](screenshots/Screenshot%202026-07-03%20111804.png)

### Gmail Email Prediction Result

![Gmail Email Prediction Result](screenshots/Screenshot%202026-07-03%20111825.png)

### About Project

![About Project](screenshots/Screenshot%202026-07-03%20111912.png)

---

## Project Structure

```text
spam-email-detector/
│
├── data/
│   └── spam.csv
│
├── models/
│   ├── spam_model.pkl
│   └── metrics.pkl
│
├── screenshots/
│   ├── Screenshot 2026-07-03 111322.png
│   ├── Screenshot 2026-07-03 111343.png
│   ├── Screenshot 2026-07-03 111408.png
│   ├── Screenshot 2026-07-03 111422.png
│   ├── Screenshot 2026-07-03 111530.png
│   ├── Screenshot 2026-07-03 111650.png
│   ├── Screenshot 2026-07-03 111804.png
│   ├── Screenshot 2026-07-03 111825.png
│   ├── Screenshot 2026-07-03 111912 - Copy.png
│   └── Screenshot 2026-07-03 111912.png
│
├── app.py
├── gmail_utils.py
├── train.py
├── nlp_utils.py
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Sample Inputs

### Spam Example

```text
Congratulations! You won a free iPhone. Click here to claim now.
```

Expected output:

```text
Spam Email Detected
```

### Ham Example

```text
Hello team, please find the project report attached. We will discuss it tomorrow.
```

Expected output:

```text
Legit Email / Ham
```

### Phishing Example

```text
Your bank account is suspended. Click here to verify account immediately.
```

Expected output:

```text
Spam Email Detected with High Phishing Risk
```

---

## Output

The app shows:

- Spam or Ham prediction
- Spam probability percentage
- Ham probability percentage
- Phishing risk level
- Risky phishing keywords found
- Number of links found
- Email checking history
- Model performance metrics
- Confusion matrix
- Gmail inbox email prediction results

---

## Gmail API Integration

The Gmail API feature allows users to connect their Gmail account and classify recent inbox emails as Spam or Ham.

The Gmail feature can:

- Connect with Google OAuth
- Read latest inbox emails
- Extract subject, sender, snippet, and body
- Predict Spam or Ham
- Show spam probability
- Show phishing risk warning

For deployment, Gmail API credentials are stored securely using Hugging Face Space secrets.

Required secrets:

```text
GOOGLE_CLIENT_ID
GOOGLE_CLIENT_SECRET
GOOGLE_REDIRECT_URI
```

Private files such as `credentials.json`, `token.json`, and `.env` are not uploaded to GitHub.

---

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/lalit71718-bit/spam-email-detector-nlp.git
```

### 2. Open project folder

```bash
cd spam-email-detector-nlp
```

### 3. Create virtual environment

```bash
python -m venv venv
```

### 4. Activate virtual environment

```bash
.\venv\Scripts\Activate.ps1
```

### 5. Install requirements

```bash
python -m pip install -r requirements.txt
```

### 6. Run the Streamlit app

```bash
streamlit run app.py
```

---

## Resume Bullet

**Spam Email Detector with NLP**  
Built an end-to-end spam email classification system using Python, NLTK, TF-IDF, Logistic Regression, Naive Bayes, Random Forest, Gmail API, and Streamlit. Compared multiple machine learning models and selected Random Forest as the best model with 98.16% accuracy. Added spam probability, email history tracking, phishing risk detection, Gmail inbox classification, and deployed the app on Hugging Face Spaces.

---

## Author

Lalit Kumar Singh
