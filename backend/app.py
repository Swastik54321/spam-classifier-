"""
app.py
------
Flask REST API and Web App serving the trained Spam/Ham classifier.

Endpoints:
    GET  /                    -> Web Interface (frontend/index.html)
    GET  /api/health, /health -> Health check
    POST /api/predict, /predict -> { "message": "..." } -> prediction result
"""

import os
import re
import string

import joblib
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ---------------------------------------------------------------------------
# Setup & Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "frontend"))

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
CORS(app)  # Allow cross-origin requests

MODEL_PATH = os.path.join(BASE_DIR, "model", "spam_classifier.joblib")
VECTORIZER_PATH = os.path.join(BASE_DIR, "model", "tfidf_vectorizer.joblib")

# Ensure required NLTK resources are available
for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.download(resource, quiet=True)
    except Exception:
        pass

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

model = None
vectorizer = None


def load_artifacts():
    global model, vectorizer
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)):
        raise FileNotFoundError(
            f"Model files not found in {os.path.join(BASE_DIR, 'model')}. Run `python train_model.py` first."
        )
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)


def clean_text(text: str) -> str:
    """Same preprocessing pipeline used at training time."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))

    tokens = word_tokenize(text)
    tokens = [
        LEMMATIZER.lemmatize(tok)
        for tok in tokens
        if tok not in STOPWORDS and len(tok) > 1
    ]
    return " ".join(tokens)


# Load artifacts at startup (crucial for WSGI / Gunicorn in production)
try:
    load_artifacts()
    print("Model and vectorizer loaded successfully.")
except Exception as e:
    print(f"Warning: Model could not be loaded at startup: {e}")


# ---------------------------------------------------------------------------
# Routes - Frontend Serving
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def serve_index():
    if os.path.exists(os.path.join(FRONTEND_DIR, "index.html")):
        return send_from_directory(FRONTEND_DIR, "index.html")
    return jsonify({"status": "Spam Classifier API is running", "endpoints": ["/api/health", "/api/predict"]})


@app.route("/<path:path>", methods=["GET"])
def serve_static_files(path):
    if os.path.exists(os.path.join(FRONTEND_DIR, path)):
        return send_from_directory(FRONTEND_DIR, path)
    return jsonify({"error": "Resource not found"}), 404


# ---------------------------------------------------------------------------
# Routes - API Endpoints
# ---------------------------------------------------------------------------
@app.route("/api/health", methods=["GET"])
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


@app.route("/api/predict", methods=["POST"])
@app.route("/predict", methods=["POST"])
def predict():
    if model is None or vectorizer is None:
        return jsonify({"error": "Model is not loaded. Please train or load the model."}), 503

    data = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()

    if not message:
        return jsonify({"error": "Field 'message' is required and cannot be empty."}), 400

    cleaned = clean_text(message)
    vec = vectorizer.transform([cleaned])

    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]  # [P(ham), P(spam)]

    label = "spam" if pred == 1 else "ham"
    confidence = float(proba[1] if pred == 1 else proba[0])

    return jsonify({
        "message": message,
        "prediction": label,
        "confidence": round(confidence * 100, 2),
        "spam_probability": round(float(proba[1]) * 100, 2),
        "ham_probability": round(float(proba[0]) * 100, 2),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
