# 🛡️ Spam vs Ham Message Classifier

A full-stack machine learning web application that classifies text messages as **Spam** or **Ham** (legitimate) in real-time. Built with Python, Scikit-learn, NLTK, Flask, and a modern responsive frontend.

---

## 📁 Project Structure

```
spam-classifier/
├── backend/
│   ├── app.py                # Flask REST API + static web server
│   ├── train_model.py        # ML training & evaluation pipeline
│   ├── requirements.txt      # Backend Python dependencies
│   ├── data/
│   │   └── spam.csv          # Labeled SMS/email dataset
│   └── model/
│       ├── spam_classifier.joblib   # Trained Naive Bayes model
│       └── tfidf_vectorizer.joblib  # Saved TF-IDF vectorizer
├── frontend/
│   ├── index.html            # Web interface
│   ├── style.css             # Styling & responsive design
│   └── script.js             # Client logic & API integration
├── app.py                    # Cloud deployment entry point
├── Procfile                  # Production server command (Gunicorn)
├── render.yaml               # 1-click Render blueprint
├── requirements.txt          # Root Python dependencies
├── .gitignore                # Git exclusions
└── README.md
```

---

## 🚀 Running Locally

### 1. Setup Environment

```bash
# Clone or open the repository folder
cd spam-classifier

# Create & activate a virtual environment
python -m venv .venv

# Windows:
.venv\Scripts\activate

# macOS / Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. (Optional) Retrain Model

The repository comes with pre-trained model artifacts in `backend/model/`. If you want to retrain:

```bash
python backend/train_model.py
```

### 3. Start the Web App

```bash
python app.py
```

Open your browser and navigate to:
👉 **`http://localhost:5000`** (serves the web interface and API together!)

---

## ☁️ How to Deploy & Run 24/7 for FREE

You can host this application online **100% free with 24/7 uptime** using **Render** + **UptimeRobot** or **Hugging Face Spaces**.

### Method 1: Render (Recommended & Easiest)

1. **Push your code to GitHub** (see the Git instructions below).
2. Go to [render.com](https://render.com) and create a free account.
3. Click **New +** → **Web Service**.
4. Connect your GitHub repository.
5. Configure the service settings:
   - **Name:** `spam-classifier` (or your preferred name)
   - **Language:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app`
   - **Instance Type:** `Free`
6. Click **Create Web Service**. Render will build and deploy your app with a free `https://your-app.onrender.com` URL.

#### ⏰ Keeping it active 24/7 (Zero Sleep):
Free tier services on Render sleep after 15 minutes of inactivity. To keep it running 24/7:
1. Go to [uptimerobot.com](https://uptimerobot.com) (free).
2. Create a new monitor:
   - **Monitor Type:** `HTTP(s)`
   - **Friendly Name:** `Spam Classifier Health`
   - **URL:** `https://your-app.onrender.com/api/health`
   - **Monitoring Interval:** `Every 10 minutes`
3. Click **Create Monitor**. Your app will stay awake 24/7 for free!

---

### Method 2: Hugging Face Spaces (True 24/7 Native Free CPU)

1. Go to [huggingface.co/spaces](https://huggingface.co/spaces) and create a new Space.
2. Select **Docker** or **Gradio** SDK.
3. Push your repository to the Hugging Face Space git remote.
4. Hugging Face provides a free 2 vCPU, 16 GB RAM container running 24/7 without spin-down.

---

## 🐙 Uploading to GitHub

Follow these steps in your terminal (PowerShell / Command Prompt):

```bash
# 1. Initialize git repository
git init

# 2. Stage all files (virtual environment is automatically ignored by .gitignore)
git add .

# 3. Create initial commit
git commit -m "Initial commit: Spam classifier full-stack web application"

# 4. Set default branch to main
git branch -M main

# 5. Link your GitHub remote repository (replace with your GitHub repo URL)
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPOSITORY_NAME>.git

# 6. Push code to GitHub
git push -u origin main
```

---

## 📡 API Reference

- **`GET /api/health`**
  - Response: `{"status": "ok", "model_loaded": true}`
- **`POST /api/predict`**
  - Request Body: `{"message": "Text to analyze"}`
  - Response:
    ```json
    {
      "message": "Congratulations! You won $1000",
      "prediction": "spam",
      "confidence": 98.45,
      "spam_probability": 98.45,
      "ham_probability": 1.55
    }
    ```
