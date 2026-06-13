import pandas as pd
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.stem import PorterStemmer


def load_data(filepath):
    df = pd.read_csv(
        filepath,
        sep="\t",
        header=None,
        names=["label", "message"],
        usecols=[0, 1],
        on_bad_lines="skip",
    )
    return df


def preprocess_text(text):
    """Clean and preprocess a single text message"""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    tokens = text.split()
    stop_words = set(ENGLISH_STOP_WORDS)
    tokens = [w for w in tokens if w not in stop_words]
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(w) for w in tokens]
    return " ".join(tokens)


def preprocess_data(df):
    """Apply preprocessing to the entire dataset"""
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    df["cleaned"] = df["message"].apply(preprocess_text)
    return df


if __name__ == "__main__":
    df = load_data("../data/spam.csv")
    df = preprocess_data(df)
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"Class distribution:\n{df['label'].value_counts()}")
