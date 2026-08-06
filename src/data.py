"""
Data loading utilities.

Expects a CSV with two columns: `label` (spam/ham or 1/0) and `text`.
Falls back to a small bundled sample dataset if none is provided, so the
project runs end-to-end out of the box (swap in a real dataset like the
UCI SMS Spam Collection or Enron-Spam for production use).
"""
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_dataset(csv_path: str | None = None) -> pd.DataFrame:
    """Load a labeled dataset. Returns DataFrame with columns: label, text."""
    if csv_path:
        df = pd.read_csv(csv_path)
    else:
        default_path = DATA_DIR / "sample_spam.csv"
        if default_path.exists():
            df = pd.read_csv(default_path)
        else:
            raise FileNotFoundError(
                "No dataset found. Provide a CSV with 'label' and 'text' columns, "
                "or run `python src/make_sample_data.py` to generate a small sample."
            )

    df = df.dropna(subset=["text"]).copy()
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df["label"] = df["label"].map(
        lambda x: 1 if x in ("spam", "1", "true") else 0
    )
    df["text"] = df["text"].astype(str)
    return df[["label", "text"]].reset_index(drop=True)
