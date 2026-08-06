"""
Text preprocessing utilities for spam classification.
"""
import re
import string


def clean_text(text: str) -> str:
    """
    Clean raw email/message text:
    - lowercase
    - remove URLs, emails, numbers
    - remove punctuation
    - collapse whitespace
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " URL ", text)
    text = re.sub(r"\S+@\S+", " EMAIL ", text)
    text = re.sub(r"\d+", " NUM ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def basic_stats(text: str) -> dict:
    """Extract simple engineered features that often help spam detection."""
    if not isinstance(text, str):
        text = ""
    num_chars = len(text)
    num_words = len(text.split())
    num_exclaim = text.count("!")
    num_upper = sum(1 for c in text if c.isupper())
    upper_ratio = num_upper / num_chars if num_chars else 0.0
    return {
        "num_chars": num_chars,
        "num_words": num_words,
        "num_exclaim": num_exclaim,
        "upper_ratio": upper_ratio,
    }
