# Spam & Phishing Email Detection
https://spam-email-detection-frontend-seven.vercel.app/
An end-to-end machine learning application in Python that classifies emails and messages as **SPAM** or **NOT SPAM (Ham)** using TF-IDF n-grams, **Multinomial Naive Bayes**, and **Linear SVM**, paired with a heuristic phishing/promotional signal detector and an interactive **Streamlit** web app.

## About the Project

This project provides a complete, reproducible workflow from exploratory data analysis (EDA) to model deployment:

- **Shared Text Preprocessing (`src/preprocess.py`):** Normalizes raw messages identically during training and inference (lowercasing, replacing URLs with `urltoken`, stripping emails/digits/punctuation, NLTK `word_tokenize`, English stop-word removal, and `PorterStemmer`).
- **Two Tuned Classifiers (`src/train.py`):** Uses a stratified 80/20 split and `TfidfVectorizer(max_features=5000, ngram_range=(1, 2))` to tune **Multinomial Naive Bayes** and **Linear SVM (`LinearSVC`)** via 5-fold `GridSearchCV`, prioritizing **spam precision** to minimize false positives on legitimate emails.
- **Heuristic Phishing & Promotional Signals (`src/features.py`):** Independently inspects messages for links, excessive uppercase letters, exclamation marks, currency symbols (`$`), and phishing/promo keywords (`verify`, `urgent`, `account`, `suspended`, `password`, `click`, `winner`, `free`, `prize`, `offer`, `limited`, `bank`, `login`), surfacing human-readable warnings alongside the ML prediction.
- **Interactive Streamlit Web App (`app.py`):** Lets users switch between Naive Bayes and SVM, paste messages (or load built-in Spam, Phishing, and Normal email examples), upload `.eml`/`.txt` email files, or optionally scan recent inbox messages locally via Gmail IMAP (`imaplib`).
- **EDA & Training Notebook (`notebooks/eda_and_training.ipynb`):** Includes class distribution, message length distributions, spam vs. ham word clouds, top 20 tokens per class, and full model comparison results.

## Problem Statement

Unsolicited spam and phishing messages waste time, clutter inboxes, and expose users to credential theft or financial scams. In practice, false positives (flagging legitimate emails as spam) are especially costly because users may miss important messages. This project builds a reproducible text classification pipeline that prioritizes **high spam precision**, compares Multinomial Naive Bayes against Linear SVM, and surfaces human-readable suspicious signals separately from the ML prediction.

## Dataset

- **Primary Dataset:** [UCI SMS Spam Collection](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip) — 5,572 labeled messages (`ham`: 4,825 / 86.59%, `spam`: 747 / 13.41%), saved as `data/spam.csv` with `label` and `text` columns.
- **Optional Extra Dataset:** If `data/extra.csv` (e.g., Enron or SpamAssassin CSV with `label` and `text` columns) is placed in `data/`, `src/train.py` automatically concatenates it with `data/spam.csv` during training.
- **Manual Fallback:** If automatic download from UCI fails, download a spam CSV (such as the Kaggle SMS Spam Collection) and save it as `data/spam.csv` with columns `label` (`spam`/`ham`) and `text`.

## Pipeline Architecture

```text
Raw Email / Message
   │
   ├──► [Heuristic Signals: src/features.py]
   │       • URL count, uppercase ratio, '!' and '$' counts
   │       • Phishing/promo keyword flags -> "Suspicious signals"
   │
   └──► [Shared Text Cleaning: src/preprocess.py -> clean_text()]
           • Lowercase
           • Replace URLs -> " urltoken "
           • Strip emails, digits, and punctuation
           • NLTK word_tokenize -> remove English stopwords -> PorterStemmer
           │
           ▼
        TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
           │
           ├──► MultinomialNB (GridSearchCV alpha=[0.1, 0.5, 1.0], cv=5, f1)
           └──► LinearSVC     (GridSearchCV C=[0.1, 1, 10], cv=5, f1)
                   │
                   ▼
        Saved Artifacts (models/*.joblib) ──► Streamlit App (app.py)
```

## Project Structure

```text
spam-detector/
├── data/spam.csv
├── notebooks/eda_and_training.ipynb
├── src/
│   ├── preprocess.py      # shared clean_text() used by training AND app
│   ├── features.py        # phishing & promotional heuristic signals
│   └── train.py           # downloads data, tunes, evaluates, saves artifacts
├── models/                # vectorizer.joblib, nb.joblib, svm.joblib
├── reports/               # confusion matrices & model_comparison.csv
├── tests/test_predict.py  # smoke test for preprocessing, signals & models
├── app.py                 # Streamlit web interface
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation & Running

1. Clone the repository and enter the project folder:
   ```bash
   git clone https://github.com/LovekushJ/spam-email-detection.git
   cd spam-email-detection
   ```

2. Create and activate a virtual environment (Python 3.10+):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run training (downloads `data/spam.csv` and NLTK data if missing, trains both models, exports `models/` and `reports/`):
   ```bash
   python src/train.py
   ```

5. Run smoke tests:
   ```bash
   pytest tests/test_predict.py
   ```

6. Launch the Streamlit web app:
   ```bash
   streamlit run app.py
   ```

## Results (UCI SMS Spam Collection — 80/20 Stratified Split, 1,115 Test Messages)

| Model | Best Params | CV Best F1 | Accuracy | Spam Precision | Spam Recall | Spam F1 | Confusion Matrix (`[TN, FP; FN, TP]`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Multinomial Naive Bayes** | `{'alpha': 0.1}` | 0.9463 | 0.9839 | **0.9925** | 0.8859 | 0.9362 | `[[965, 1], [17, 132]]` |
| **Linear SVM (`LinearSVC`)** | `{'C': 1}` | 0.9370 | 0.9839 | 0.9781 | **0.8993** | **0.9371** | `[[963, 3], [15, 134]]` |

**Selected Best Model:** **Multinomial Naive Bayes (`alpha=0.1`)** — Because we prioritize **spam precision** so legitimate emails are not misclassified as spam, Multinomial Naive Bayes wins with **99.25% spam precision** (only 1 false positive out of 966 ham messages, vs. 3 false positives for Linear SVM), while tying in overall accuracy (98.39%) and achieving comparable F1 (0.9362 vs. 0.9371).

Generated evaluation plots are saved under `reports/`:
- `reports/model_comparison.csv`
- `reports/confusion_matrix_nb.png`
- `reports/confusion_matrix_svm.png`
- `reports/confusion_matrices.png`

![Confusion Matrices](reports/confusion_matrices.png)

## Screenshots

> Add screenshots of your running Streamlit UI and generated confusion matrices here after launching the app locally:
>
> - `![Streamlit App](docs/screenshot_app.png)` *(placeholder)*
> - `![Confusion Matrices](reports/confusion_matrices.png)`

## How to Test with Your Own Email

1. **Paste directly:** Open the **Paste or Upload Email** tab in `streamlit run app.py`, paste the email subject and body (or click one of the 3 example buttons), and click **Check**.
2. **Upload `.eml` or `.txt`:** Switch to the **Upload `.eml / .txt`** tab and upload an exported email file; it is parsed with Python's built-in `email` library.
3. **Check my Gmail (local only):**
   - Generate a Google **App Password** (never use your main account password).
   - Set `GMAIL_ADDRESS` and `GMAIL_APP_PASSWORD` as environment variables or in `.streamlit/secrets.toml` (ignored by `.gitignore`).
   - Open the **Check my Gmail (local only)** tab to fetch and classify the last `N` inbox emails.
   - **Security warning:** Never commit `.streamlit/secrets.toml` or deploy the app publicly with personal Gmail credentials configured.

## Limitations

- **Short-text domain bias:** The primary dataset consists of SMS messages, which are short, informal, and often use mobile shorthand (`txt`, `u`, `call`, `claim`). Long multi-paragraph corporate emails, HTML newsletters, or modern spear-phishing emails may differ in vocabulary and length distribution, so accuracy on full-length emails may be lower unless supplemented via `data/extra.csv`.
- **Static keyword heuristics:** Heuristic signals in `src/features.py` are rule-based indicators for user transparency, not standalone classifiers.
- **SVM confidence calibration:** `LinearSVC` outputs raw margin scores converted via logistic sigmoid rather than calibrated probabilities (unlike `MultinomialNB`).

## Future Work

- Train with `data/extra.csv` combining Enron / SpamAssassin long-form email corpora alongside SMS data.
- Wrap `LinearSVC` with `CalibratedClassifierCV` for calibrated SVM probability estimates.
- Evaluate transformer-based embeddings or lightweight fine-tuned encoders (e.g., DistilBERT) for subtle phishing detection.
- Add SHAP/LIME or top TF-IDF feature explanations per prediction in the UI.

## Deploying Backend on Render + Frontend on Vercel

This repository is pre-configured to run the **FastAPI ML backend (`api.py`) on Render** and the **web frontend (`frontend/`) on Vercel**.

### 1. Deploy the Backend on Render
1. Go to [dashboard.render.com](https://dashboard.render.com/) → **New +** → **Web Service** (or **Blueprint** using [`render.yaml`](render.yaml)).
2. Connect your GitHub repository: `LovekushJ/spam-email-detection`.
3. Configure the service (auto-filled if using `render.yaml`):
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt && python -c "from src.preprocess import ensure_nltk_data; ensure_nltk_data()"`
   - **Start Command:** `uvicorn api:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/health`
4. Click **Deploy Web Service** and copy your live Render URL (e.g. `https://spam-email-detection-api.onrender.com`).

### 2. Deploy the Frontend on Vercel
1. Open [`frontend/config.js`](frontend/config.js) and set `API_BASE_URL` to your Render URL (e.g. `https://spam-email-detection-api.onrender.com`), then commit and push (or paste your Render URL directly into the **Render Backend API URL** bar in the web UI after deployment).
2. Go to [vercel.com/new](https://vercel.com/new) and import `LovekushJ/spam-email-detection`.
3. Leave the framework preset as **Other** (`vercel.json` automatically serves `frontend/`) and click **Deploy**.
4. *(Optional security hardening)* Once Vercel gives you a domain (e.g. `https://spam-email-detection.vercel.app`), set `ALLOWED_ORIGINS` in Render's Environment Variables to that exact URL.

### Running the API + Frontend Locally
```bash
# Terminal 1: start FastAPI backend
uvicorn api:app --reload --port 8000

# Terminal 2: serve static frontend
python -m http.server 3000 --directory frontend
```
Then open `http://localhost:3000`.

## Deploying to Streamlit Community Cloud

1. Push this repository (including `app.py`, `requirements.txt`, `src/`, and trained `models/*.joblib` — or run `python src/train.py` during setup) to GitHub.
   - Do **not** commit `.streamlit/secrets.toml` or any personal Gmail credentials.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your GitHub repository, branch, and set **Main file path** to `app.py`.
4. Click **Deploy** — Streamlit Community Cloud will install packages from `requirements.txt` and serve the app. (Leave Gmail secrets unset on public deployments so the local-only Gmail tab stays disabled.)
