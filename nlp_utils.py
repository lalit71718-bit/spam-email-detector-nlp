import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    STOP_WORDS = set(stopwords.words("english"))

stemmer = PorterStemmer()


def clean_text(text):
    """
    Clean raw email/message text:
    1. Convert to lowercase
    2. Remove links and email addresses
    3. Remove punctuation and numbers
    4. Tokenize text
    5. Remove stopwords
    6. Apply stemming
    """

    text = str(text).lower()

    # Replace links and email addresses
    text = re.sub(r"http\S+|www\S+|https\S+", " link ", text)
    text = re.sub(r"\S+@\S+", " email ", text)

    # Keep only alphabets
    text = re.sub(r"[^a-zA-Z]", " ", text)

    # Tokenization
    words = text.split()

    # Stopword removal + stemming
    cleaned_words = []

    for word in words:
        if word not in STOP_WORDS and len(word) > 2:
            root_word = stemmer.stem(word)
            cleaned_words.append(root_word)

    return cleaned_words


def detect_phishing_keywords(text):
    """
    Simple rule-based phishing warning.
    This is not a trained phishing model.
    It checks for risky words and links.
    """

    text_lower = str(text).lower()

    phishing_keywords = [
        "verify account",
        "account suspended",
        "login immediately",
        "password expired",
        "update password",
        "bank account",
        "credit card",
        "urgent action",
        "click here",
        "confirm identity",
        "security alert",
        "unusual activity",
        "limited time",
        "claim now",
        "free gift",
        "reset your password",
        "payment failed"
    ]

    found_keywords = []

    for keyword in phishing_keywords:
        if keyword in text_lower:
            found_keywords.append(keyword)

    link_count = len(re.findall(r"http\S+|www\S+|https\S+", text_lower))

    risk_score = len(found_keywords) * 15 + link_count * 20
    risk_score = min(risk_score, 100)

    if risk_score >= 50:
        risk_level = "High"
    elif risk_score >= 25:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return risk_level, risk_score, found_keywords, link_count