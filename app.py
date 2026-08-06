"""
Streamlit frontend for the spam email classification system.

Run with:
    streamlit run app.py
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from data import load_dataset  # noqa: E402
from train import train, MODEL_REGISTRY  # noqa: E402
from preprocessing import basic_stats  # noqa: E402

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
ACTIVE_MODEL_PATH = MODELS_DIR / "spam_model.joblib"
DATA_DIR = ROOT / "data"

st.set_page_config(
    page_title="Spam Email Classifier",
    page_icon="📧",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_model(path: Path, _mtime: float):
    """Cached model load; _mtime busts the cache when the file changes."""
    return joblib.load(path)


def get_active_model():
    if not ACTIVE_MODEL_PATH.exists():
        return None
    mtime = ACTIVE_MODEL_PATH.stat().st_mtime
    return load_model(ACTIVE_MODEL_PATH, mtime)


def predict_message(pipeline, text: str):
    pred = pipeline.predict([text])[0]
    proba = None
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba([text])[0]
    return pred, proba


# ----------------------------------------------------------------------
# Sidebar: navigation + model status
# ----------------------------------------------------------------------
st.sidebar.title("📧 Spam Classifier")
page = st.sidebar.radio(
    "Navigate",
    ["Classify", "Batch Classify", "Train Model", "Dataset"],
)

st.sidebar.divider()
model = get_active_model()
if model is not None:
    st.sidebar.success("Active model loaded ✅")
else:
    st.sidebar.warning("No trained model found. Go to **Train Model** first.")

# ----------------------------------------------------------------------
# Page: Classify (single message)
# ----------------------------------------------------------------------
if page == "Classify":
    st.title("Classify a message")
    st.caption("Paste an email or SMS message to check whether it's spam or legitimate.")

    if model is None:
        st.info("No model available yet — train one on the **Train Model** page.")
    else:
        default_text = "Congratulations! You've won a free prize, click here to claim now!!!"
        text = st.text_area("Message text", value=default_text, height=180)

        col1, col2 = st.columns([1, 4])
        classify_clicked = col1.button("Classify", type="primary", use_container_width=True)

        if classify_clicked and text.strip():
            pred, proba = predict_message(model, text)
            label = "🚫 SPAM" if pred == 1 else "✅ HAM (not spam)"

            if pred == 1:
                st.error(f"### {label}")
            else:
                st.success(f"### {label}")

            if proba is not None:
                spam_prob = proba[1]
                ham_prob = proba[0]
                m1, m2 = st.columns(2)
                m1.metric("Spam probability", f"{spam_prob:.1%}")
                m2.metric("Ham probability", f"{ham_prob:.1%}")
                st.progress(float(spam_prob))

            with st.expander("Message stats"):
                stats = basic_stats(text)
                st.json(stats)
        elif classify_clicked:
            st.warning("Please enter some text to classify.")

# ----------------------------------------------------------------------
# Page: Batch Classify (CSV upload)
# ----------------------------------------------------------------------
elif page == "Batch Classify":
    st.title("Batch classify messages")
    st.caption("Upload a CSV with a `text` column to classify many messages at once.")

    if model is None:
        st.info("No model available yet — train one on the **Train Model** page.")
    else:
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            df = pd.read_csv(uploaded)
            if "text" not in df.columns:
                st.error("CSV must contain a `text` column.")
            else:
                preds = model.predict(df["text"].astype(str))
                df["prediction"] = ["spam" if p == 1 else "ham" for p in preds]
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(df["text"].astype(str))[:, 1]
                    df["spam_probability"] = probs.round(4)

                st.dataframe(df, use_container_width=True)

                spam_count = int((preds == 1).sum())
                c1, c2, c3 = st.columns(3)
                c1.metric("Total messages", len(df))
                c2.metric("Flagged spam", spam_count)
                c3.metric("Spam rate", f"{spam_count / len(df):.1%}" if len(df) else "0%")

                csv_out = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download results as CSV",
                    data=csv_out,
                    file_name="classified_messages.csv",
                    mime="text/csv",
                )

# ----------------------------------------------------------------------
# Page: Train Model
# ----------------------------------------------------------------------
elif page == "Train Model":
    st.title("Train a model")
    st.caption("Train on the bundled sample dataset or upload your own labeled CSV (`label`, `text`).")

    data_source = st.radio("Data source", ["Bundled sample dataset", "Upload CSV"], horizontal=True)

    uploaded_path = None
    if data_source == "Upload CSV":
        uploaded = st.file_uploader("Upload labeled CSV (columns: label, text)", type=["csv"])
        if uploaded is not None:
            uploaded_path = DATA_DIR / "uploaded_train.csv"
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            with open(uploaded_path, "wb") as f:
                f.write(uploaded.getbuffer())
            st.success(f"Saved upload with {sum(1 for _ in open(uploaded_path)) - 1} rows.")

    model_choice = st.selectbox(
        "Model type",
        list(MODEL_REGISTRY.keys()),
        format_func=lambda m: {
            "nb": "Multinomial Naive Bayes (fast, strong baseline)",
            "logreg": "Logistic Regression (balanced, interpretable)",
            "svm": "Linear SVM (calibrated, often highest accuracy)",
        }[m],
    )
    test_size = st.slider("Test set size", 0.1, 0.4, 0.2, 0.05)

    if st.button("Train model", type="primary"):
        data_path = str(uploaded_path) if uploaded_path else None
        with st.spinner("Training model..."):
            try:
                pipeline, metrics = train(data_path, model_choice, test_size=test_size)
            except FileNotFoundError as e:
                st.error(str(e))
            else:
                st.success("Model trained and saved as the active model.")
                c1, c2 = st.columns(2)
                c1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
                c2.metric("F1 score", f"{metrics['f1']:.2%}")
                if "roc_auc" in metrics:
                    st.metric("ROC AUC", f"{metrics['roc_auc']:.2%}")

                st.text("Classification report")
                st.code(metrics["report"])

                cm = metrics["confusion_matrix"]
                cm_df = pd.DataFrame(
                    cm, index=["Actual: ham", "Actual: spam"], columns=["Pred: ham", "Pred: spam"]
                )
                st.text("Confusion matrix")
                st.dataframe(cm_df, use_container_width=True)

                st.cache_resource.clear()

# ----------------------------------------------------------------------
# Page: Dataset
# ----------------------------------------------------------------------
elif page == "Dataset":
    st.title("Dataset overview")

    try:
        df = load_dataset()
        c1, c2, c3 = st.columns(3)
        c1.metric("Total messages", len(df))
        c2.metric("Spam", int((df["label"] == 1).sum()))
        c3.metric("Ham", int((df["label"] == 0).sum()))

        st.bar_chart(df["label"].map({0: "ham", 1: "spam"}).value_counts())
        st.dataframe(
            df.assign(label=df["label"].map({0: "ham", 1: "spam"})),
            use_container_width=True,
            height=400,
        )
    except FileNotFoundError as e:
        st.warning(str(e))
        if st.button("Generate sample dataset"):
            sys.path.insert(0, str(ROOT / "src"))
            from make_sample_data import main as make_sample

            make_sample()
            st.rerun()
