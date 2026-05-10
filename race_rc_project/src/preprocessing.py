import os
import re
import string
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────

BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

os.makedirs(PROCESSED_DIR, exist_ok=True)

DATA_SIZE = None  # set number for debugging

# ─────────────────────────────────────────────
# SAFE CLEANING
# ─────────────────────────────────────────────

def clean_text(text):
    if text is None:
        return ""

    if isinstance(text, float) and np.isnan(text):
        return ""

    text = str(text).lower()
    text = text.replace("nan", "")
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()

    return text


def safe_str(x):
    if x is None:
        return ""
    if isinstance(x, float) and np.isnan(x):
        return ""
    x = str(x).strip()
    if x.lower() == "nan":
        return ""
    return x


# ─────────────────────────────────────────────
# SENTENCE SPLITTER (FIXED + REQUIRED)
# ─────────────────────────────────────────────

def split_into_sentences(text):
    if not isinstance(text, str):
        text = str(text)

    text = text.replace("\n", " ")
    sentences = re.split(r"(?<=[.!?])\s+", text)

    return [s.strip() for s in sentences if len(s.strip()) > 5]


# ─────────────────────────────────────────────
# TOKENIZER
# ─────────────────────────────────────────────

STOPWORDS = set([
    "a","an","the","is","it","in","on","at","to","for","of",
    "and","or","but","this","that","are","was","were","be"
])

def tokenize(text):
    text = clean_text(text)
    return [w for w in text.split() if w not in STOPWORDS and len(w) > 1]


# ─────────────────────────────────────────────
# LOAD DATA (RACE FORMAT SAFE)
# ─────────────────────────────────────────────

def load_data():
    path = os.path.join(RAW_DIR, "train.csv")

    df = pd.read_csv(path, nrows=DATA_SIZE)

    # SAFE CLEAN ALL COLUMNS
    for col in ["article", "question", "A", "B", "C", "D", "answer"]:
        if col in df.columns:
            df[col] = df[col].apply(safe_str)

    # REMOVE BAD ROWS
    df = df[
        (df["article"].str.len() > 20) &
        (df["question"].str.len() > 3)
    ]

    df = df[df["answer"].isin(["A", "B", "C", "D"])]

    df = df.reset_index(drop=True)

    train, temp = train_test_split(df, test_size=0.2, random_state=42)
    val, test = train_test_split(temp, test_size=0.5, random_state=42)

    return {"train": train, "val": val, "test": test}


# ─────────────────────────────────────────────
# TF-IDF (MODEL A CORE FEATURE)
# ─────────────────────────────────────────────

def build_tfidf_vectorizer(texts):
    vec = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1,2),
        stop_words="english"
    )
    vec.fit(texts)
    return vec


def tfidf_cosine(a, b, vec):
    a = clean_text(a)
    b = clean_text(b)

    if not a or not b:
        return 0.0

    v = vec.transform([a, b])
    return float(cosine_similarity(v[0], v[1])[0][0])


# ─────────────────────────────────────────────
# MODEL A DATASET BUILDER (FIXED)
# ─────────────────────────────────────────────

def build_model_a_dataset(df):
    texts = []
    labels = []

    for _, row in df.iterrows():

        correct = clean_text(row["answer"])

        for opt in ["A","B","C","D"]:

            opt_text = clean_text(row[opt])

            if opt_text == "":
                continue

            combined = (
                clean_text(row["article"]) + " " +
                clean_text(row["question"]) + " " +
                opt_text
            )

            texts.append(combined)
            labels.append(1 if opt == correct else 0)

    return texts, labels


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def run_preprocessing():

    print("Loading data...")
    splits = load_data()

    train = splits["train"]
    val = splits["val"]
    test = splits["test"]

    print("Building TF-IDF...")
    tfidf = build_tfidf_vectorizer(train["article"].astype(str))

    print("Building datasets...")

    train_texts, train_labels = build_model_a_dataset(train)
    val_texts, val_labels = build_model_a_dataset(val)
    test_texts, test_labels = build_model_a_dataset(test)

    print("Saving cleaned datasets...")

    train.to_csv(os.path.join(PROCESSED_DIR, "train_clean.csv"), index=False)
    val.to_csv(os.path.join(PROCESSED_DIR, "val_clean.csv"), index=False)
    test.to_csv(os.path.join(PROCESSED_DIR, "test_clean.csv"), index=False)

    import pickle
    with open(os.path.join(PROCESSED_DIR, "tfidf.pkl"), "wb") as f:
        pickle.dump(tfidf, f)

    print("\nDONE — PREPROCESSING SUCCESSFUL (MODEL A READY)")


# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    run_preprocessing()