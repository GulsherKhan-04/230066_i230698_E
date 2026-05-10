import os
import sys
import numpy as np
import pandas as pd
import pickle
import joblib

from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocessing import (
    PROCESSED_DIR,
    tokenize,
    clean_text,
    split_into_sentences
)

# ─────────────────────────────
# PATHS
# ─────────────────────────────

MODEL_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "models",
    "model_b",
    "traditional"
)

os.makedirs(MODEL_DIR, exist_ok=True)

# ─────────────────────────────
# LOAD TFIDF
# ─────────────────────────────

tfidf_path = os.path.join(PROCESSED_DIR, "tfidf_vectorizer.pkl")

with open(tfidf_path, "rb") as f:
    tfidf_vec = pickle.load(f)

# ─────────────────────────────
# CORE FUNCTIONS
# ─────────────────────────────

def tfidf_sim(a, b):
    vecs = tfidf_vec.transform([str(a), str(b)])
    return cosine_similarity(vecs[0], vecs[1])[0][0]


def extract_keywords(text, k=10):
    tokens = [t for t in tokenize(text) if len(t) > 3]
    return [w for w, _ in Counter(tokens).most_common(k)]


# ─────────────────────────────
# DISTRACTOR FEATURES
# ─────────────────────────────

def distractor_features(candidate, answer, article):
    return [
        tfidf_sim(candidate, answer),     # similarity to correct answer
        tfidf_sim(candidate, article),    # contextual relevance
        len(set(candidate) & set(answer)) / (len(answer) + 1e-9),
        article.lower().count(candidate.lower()) / (len(tokenize(article)) + 1e-9),
        min(len(candidate) / 20.0, 1.0)
    ]


# ─────────────────────────────
# TRAIN DATA (FULL DATASET)
# ─────────────────────────────

def build_distractor_data(df):
    X, y = [], []

    for _, row in df.iterrows():
        article = str(row["article"])
        correct = str(row[str(row["answer"])])

        wrong_opts = [
            str(row[o]) for o in ["A", "B", "C", "D"]
            if o != row["answer"]
        ]

        # POSITIVE (real distractors)
        for w in wrong_opts:
            X.append(distractor_features(w, correct, article))
            y.append(1)

        # NEGATIVE (random words)
        words = extract_keywords(article, 40)
        for w in words[:3]:
            if w not in wrong_opts:
                X.append(distractor_features(w, correct, article))
                y.append(0)

    return np.array(X), np.array(y)


# ─────────────────────────────
# TRAIN DISTRACTOR MODEL
# ─────────────────────────────

def train_distractor(X, y):
    model = LogisticRegression(
        max_iter=1500,
        C=2.0,
        class_weight="balanced"
    )
    model.fit(X, y)
    return model


# ─────────────────────────────
# HINT FEATURES (FIXED)
# ─────────────────────────────

def hint_features(sentence, question, idx, total):
    q = set(tokenize(question))
    s = set(tokenize(sentence))

    return [
        len(q & s) / (len(q) + 1e-9),   # overlap
        idx / max(total - 1, 1),        # position
        len(s) / 50.0,                  # sentence length
        tfidf_sim(sentence, question)   # semantic similarity
    ]


# ─────────────────────────────
# HINT DATA (FULL DATASET)
# ─────────────────────────────

def build_hint_data(df):
    X, y = [], []

    for _, row in df.iterrows():
        article = str(row["article"])
        question = str(row["question"])

        sentences = split_into_sentences(article)
        if not sentences:
            continue

        scores = [
            tfidf_sim(question, s) for s in sentences
        ]

        best = int(np.argmax(scores))

        for i, s in enumerate(sentences):
            X.append(hint_features(s, question, i, len(sentences)))
            y.append(1 if i == best else 0)

    return np.array(X), np.array(y)


# ─────────────────────────────
# TRAIN HINT MODEL
# ─────────────────────────────

def train_hint(X, y):
    model = LogisticRegression(
        max_iter=1500, 
        C=2.0,
        class_weight="balanced"
    )
    model.fit(X, y)
    return model


# ─────────────────────────────
# DISTRACTOR GENERATION
# ─────────────────────────────

def generate_distractors(article, answer, model, n=3):
    candidates = extract_keywords(article, 60)

    scored = []
    for c in candidates:
        score = model.predict_proba(
            [distractor_features(c, answer, article)]
        )[0][1]
        scored.append((score, c))

    scored.sort(reverse=True)

    seen = set()
    result = []

    for _, c in scored:
        if c[:4] in seen:
            continue
        seen.add(c[:4])
        result.append(c)
        if len(result) == n:
            break

    return result


# ─────────────────────────────
# HINT GENERATION (FIXED + STRONG)
# ─────────────────────────────

def generate_hints(article, question, model, n=3):
    sentences = split_into_sentences(article)

    if not sentences:
        return ["Read carefully", "Focus keywords", "Check passage"]

    scored = []
    for i, s in enumerate(sentences):
        score = model.predict_proba(
            [hint_features(s, question, i, len(sentences))]
        )[0][1]
        scored.append((score, s))

    scored.sort(reverse=True)

    top = [s for _, s in scored[:n]]

    hints = []

    if len(top) > 0:
        kws = extract_keywords(top[-1], 4)
        hints.append(f"Hint 1: Think about {' '.join(kws)}")

    if len(top) > 1:
        hints.append(f"Hint 2: {top[1][:120]}")

    if len(top) > 2:
        hints.append(f"Hint 3: {top[0][:150]}")

    return hints


# ─────────────────────────────
# MAIN TRAINING (FULL DATA)
# ─────────────────────────────

def train_all():
    print("MODEL B FULL TRAINING STARTED")

    train = pd.read_csv(os.path.join(PROCESSED_DIR, "train_clean.csv"))
    val = pd.read_csv(os.path.join(PROCESSED_DIR, "val_clean.csv"))

    print("Building dataset...")

    Xd, yd = build_distractor_data(train)
    Xh, yh = build_hint_data(train)

    print("Training models...")

    dist_model = train_distractor(Xd, yd)
    hint_model = train_hint(Xh, yh)

    print("Evaluating...")

    dist_preds = dist_model.predict(Xd)
    hint_preds = hint_model.predict(Xh)

    dist_metrics = {
        "acc": accuracy_score(yd, dist_preds),
        "f1": f1_score(yd, dist_preds)
    }

    hint_metrics = {
        "acc": accuracy_score(yh, hint_preds)
    }

    joblib.dump(dist_model, os.path.join(MODEL_DIR, "distractor.pkl"))
    joblib.dump(hint_model, os.path.join(MODEL_DIR, "hint.pkl"))

    joblib.dump(
        {
            "distractor": dist_metrics,
            "hint": hint_metrics
        },
        os.path.join(MODEL_DIR, "metrics.pkl")
    )

    print("MODEL B TRAINING COMPLETE")


if __name__ == "__main__":
    train_all()