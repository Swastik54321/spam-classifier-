"""
train_model.py
----------------
Trains a Spam vs Ham text classifier.

Pipeline:
  1. Load labeled SMS/email data (data/spam.csv)
  2. Preprocess text: lowercase, remove punctuation/numbers,
     tokenize, remove stopwords, lemmatize (NLTK)
  3. Vectorize with TF-IDF
  4. Train a Multinomial Naive Bayes classifier
  5. Evaluate with Accuracy, Precision, Recall, F1-score
  6. Save the trained model + vectorizer to /model for the API to use

Run:
    python train_model.py
"""

import re
import string
import joblib
import pandas as pd

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ---------------------------------------------------------------------------
# 1. Download required NLTK resources (only downloads if not already present)
# ---------------------------------------------------------------------------
for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


# ---------------------------------------------------------------------------
# 2. Text preprocessing
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/numbers, tokenize, remove stopwords, lemmatize."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # remove URLs
    text = re.sub(r"\d+", " ", text)                      # remove numbers
    text = text.translate(str.maketrans("", "", string.punctuation))  # remove punctuation

    tokens = word_tokenize(text)
    tokens = [
        LEMMATIZER.lemmatize(tok)
        for tok in tokens
        if tok not in STOPWORDS and len(tok) > 1
    ]
    return " ".join(tokens)


def main():
    # -----------------------------------------------------------------
    # 3. Load data
    # -----------------------------------------------------------------
    df = pd.read_csv("data/spam.csv")
    df = df.dropna(subset=["label", "message"])
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

    print(f"Loaded {len(df)} messages "
          f"({(df.label_num == 1).sum()} spam / {(df.label_num == 0).sum()} ham)")

    print("Preprocessing text (tokenize, remove stopwords, lemmatize)...")
    df["clean_message"] = df["message"].apply(clean_text)

    # -----------------------------------------------------------------
    # 4. Train / test split
    # -----------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_message"],
        df["label_num"],
        test_size=0.2,
        random_state=42,
        stratify=df["label_num"],
    )

    # -----------------------------------------------------------------
    # 5. TF-IDF feature extraction
    # -----------------------------------------------------------------
    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # -----------------------------------------------------------------
    # 6. Train Naive Bayes model
    # -----------------------------------------------------------------
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    # -----------------------------------------------------------------
    # 7. Evaluate
    # -----------------------------------------------------------------
    y_pred = model.predict(X_test_vec)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print("\n===== Model Performance =====")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

    # -----------------------------------------------------------------
    # 8. Save model + vectorizer for the Flask API
    # -----------------------------------------------------------------
    joblib.dump(model, "model/spam_classifier.joblib")
    joblib.dump(vectorizer, "model/tfidf_vectorizer.joblib")
    print("\nSaved model to model/spam_classifier.joblib")
    print("Saved vectorizer to model/tfidf_vectorizer.joblib")


if __name__ == "__main__":
    main()
