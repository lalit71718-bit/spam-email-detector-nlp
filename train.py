import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from nlp_utils import clean_text


DATA_PATH = "data/spam.csv"


def load_dataset(path):
    """
    Supports datasets with:
    1. v1, v2 columns
    2. text, label columns
    3. Text, Spam columns
    """

    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")

    print("Original columns:", list(df.columns))

    # Remove unwanted unnamed columns
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    # Convert column names to lowercase
    df.columns = df.columns.str.lower()

    if "v1" in df.columns and "v2" in df.columns:
        df = df[["v2", "v1"]]
        df.columns = ["text", "label"]

    elif "text" in df.columns and "label" in df.columns:
        df = df[["text", "label"]]

    elif "text" in df.columns and "spam" in df.columns:
        df = df[["text", "spam"]]
        df.columns = ["text", "label"]

    else:
        raise ValueError("Dataset must contain v1/v2 or text/label columns.")

    # Convert labels to 0 and 1
    df["label"] = df["label"].astype(str).str.lower().str.strip()

    df["label"] = df["label"].replace({
        "ham": "0",
        "spam": "1",
        "not spam": "0",
        "legit": "0",
        "legitimate": "0"
    })

    df["label"] = df["label"].astype(int)

    # Remove missing and duplicate rows
    df = df.dropna()
    df = df.drop_duplicates()

    return df


def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "Multinomial Naive Bayes": MultinomialNB(),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        )
    }

    results = {}
    trained_pipelines = {}

    for model_name, classifier in models.items():
        print(f"\nTraining {model_name}...")

        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                analyzer=clean_text,
                max_features=5000
            )),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        results[model_name] = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "confusion_matrix": cm.tolist()
        }

        trained_pipelines[model_name] = pipeline

        print("Accuracy:", accuracy)
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1 Score:", f1)
        print("Confusion Matrix:")
        print(cm)

    return results, trained_pipelines


def main():
    df = load_dataset(DATA_PATH)

    print("\nDataset loaded successfully")
    print("Total emails/messages:", len(df))
    print("\nLabel count:")
    print(df["label"].value_counts())

    total_emails = len(df)
    spam_count = df["label"].sum()
    ham_count = total_emails - spam_count
    spam_percentage = (spam_count / total_emails) * 100

    print("\nDataset Summary")
    print("Ham:", ham_count)
    print("Spam:", spam_count)
    print("Spam Percentage:", round(spam_percentage, 2), "%")
    print("Missing values:")
    print(df.isnull().sum())

    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    results, trained_pipelines = train_and_evaluate_models(
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Select best model using F1 score
    best_model_name = max(
        results,
        key=lambda name: results[name]["f1_score"]
    )

    best_model = trained_pipelines[best_model_name]

    print("\nBest Model:", best_model_name)
    print("Best F1 Score:", results[best_model_name]["f1_score"])

    os.makedirs("models", exist_ok=True)

    joblib.dump(best_model, "models/spam_model.pkl")

    final_metrics = {
        "best_model": best_model_name,
        "dataset_summary": {
            "total": int(total_emails),
            "ham": int(ham_count),
            "spam": int(spam_count),
            "spam_percentage": round(spam_percentage, 2)
        },
        "all_model_results": results,
        "best_model_metrics": results[best_model_name]
    }

    joblib.dump(final_metrics, "models/metrics.pkl")

    print("\nModel saved successfully:")
    print("models/spam_model.pkl")
    print("models/metrics.pkl")


if __name__ == "__main__":
    main()