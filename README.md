# Spam Email Classification System

A spam/ham email classifier with a Streamlit UI, TF-IDF feature extraction, and scikit-learn models (Naive Bayes, Logistic Regression, Linear SVM).

## Stack

- **Python**: 3.10
- **Frontend**: Streamlit
- **ML**: scikit-learn (TF-IDF + Naive Bayes / Logistic Regression / Linear SVM)
- **Data**: pandas, numpy
- **Project management**: `uv` or `pip`

## Project structure

```
spam-classifier/
├── app.py                  # Streamlit frontend
├── pyproject.toml          # uv/pip project config
├── requirements.txt        # pip requirements (alternative to pyproject.toml)
├── data/
│   └── sample_spam.csv     # generated sample dataset (40 rows)
├── models/
│   └── spam_model.joblib   # active trained model (created after training)
└── src/
    ├── data.py             # dataset loading
    ├── preprocessing.py    # text cleaning + feature stats
    ├── make_sample_data.py # generates bundled sample dataset
    └── train.py            # training pipeline (CLI + importable)
```

## Setup

### Using `uv` (recommended)

```bash
uv venv --python 3.10
source .venv/bin/activate      # Windows: .venv\Scripts\activate
uv pip install -e .
```

### Using `pip`

```bash
python3.10 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### 1. Generate the sample dataset (optional — a demo dataset ships in `data/sample_spam.csv`)

```bash
python src/make_sample_data.py
```

### 2. Train a model

```bash
python src/train.py --model nb        # Naive Bayes (default, fast baseline)
python src/train.py --model logreg    # Logistic Regression
python src/train.py --model svm       # Linear SVM (calibrated probabilities)
```

Use your own labeled dataset (CSV with `label` and `text` columns, label = `spam`/`ham` or `1`/`0`):

```bash
python src/train.py --data path/to/your_data.csv --model logreg
```

This saves the trained pipeline to `models/spam_model.joblib` (the "active" model used by the app) and a copy named per model type.

### 3. Launch the app

```bash
streamlit run app.py
```

The app has four pages:
- **Classify** — paste a single message and get a spam/ham prediction with probability.
- **Batch Classify** — upload a CSV of messages and download predictions.
- **Train Model** — train a new model from the UI, on the sample data or your own upload.
- **Dataset** — view class balance and browse the training data.

## Swapping in a real dataset

The bundled 40-row sample is for demoing the pipeline only. For real-world accuracy, swap in a public dataset such as:
- [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- [Enron-Spam](http://www2.aueb.gr/users/ion/data/enron-spam/)
- [SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/)

Format it as a CSV with `label` (`spam`/`ham`) and `text` columns and pass it via `--data` or the **Train Model** page's upload option.

## Notes on the ML pipeline

- **Vectorization**: `TfidfVectorizer` with unigrams+bigrams, English stop-word removal, and a custom cleaner (`src/preprocessing.py`) that normalizes URLs/emails/numbers before vectorizing.
- **Models**: swappable via `MODEL_REGISTRY` in `src/train.py` — Multinomial Naive Bayes, Logistic Regression (balanced class weights), and Linear SVM (wrapped in `CalibratedClassifierCV` for probability outputs).
- **Extending**: to add a new model, register it in `MODEL_REGISTRY` in `src/train.py`; it will automatically appear in the Streamlit training UI.
