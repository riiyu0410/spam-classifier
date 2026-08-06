"""
Train a spam classifier: TF-IDF vectorizer + Multinomial Naive Bayes
(also supports Logistic Regression / Linear SVM via --model).

Usage:
    python src/train.py --data data/sample_spam.csv --model nb
"""
import argparse
import joblib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    roc_auc_score,
)

from data import load_dataset
from preprocessing import clean_text

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

MODEL_REGISTRY = {
    "nb": lambda: MultinomialNB(),
    "logreg": lambda: LogisticRegression(max_iter=1000, class_weight="balanced"),
    "svm": lambda: CalibratedClassifierCV(LinearSVC(class_weight="balanced")),
}


def build_pipeline(model_name: str) -> Pipeline:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(MODEL_REGISTRY)}")

    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            ("clf", MODEL_REGISTRY[model_name]()),
        ]
    )


def train(data_path: str | None, model_name: str, test_size: float = 0.2, seed: int = 42):
    df = load_dataset(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=test_size, random_state=seed, stratify=df["label"]
    )

    pipeline = build_pipeline(model_name)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else None

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "report": classification_report(y_test, y_pred, target_names=["ham", "spam"]),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    if y_proba is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_test, y_proba)
        except ValueError:
            pass

    print(f"\n=== Model: {model_name} ===")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 score: {metrics['f1']:.4f}")
    if "roc_auc" in metrics:
        print(f"ROC AUC : {metrics['roc_auc']:.4f}")
    print("\nClassification report:\n", metrics["report"])
    print("Confusion matrix:\n", metrics["confusion_matrix"])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / f"spam_model_{model_name}.joblib"
    joblib.dump(pipeline, model_path)
    # also save as the "active" model used by the Streamlit app
    joblib.dump(pipeline, MODELS_DIR / "spam_model.joblib")
    print(f"\nSaved model to {model_path} and models/spam_model.joblib")

    return pipeline, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train spam classifier")
    parser.add_argument("--data", type=str, default=None, help="Path to CSV with label,text columns")
    parser.add_argument("--model", type=str, default="nb", choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(args.data, args.model, args.test_size, args.seed)
