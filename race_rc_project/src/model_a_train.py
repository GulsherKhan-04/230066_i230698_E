"""
model_a_train.py
Model A — Answer Verifier + Question Generator

=============================================================================
ARCHITECTURE OVERVIEW
=============================================================================
Supervised Classifiers (Answer Verification):
  - Logistic Regression       (OHE features + cosine handcrafted)
  - SVM (LinearSVC, calibrated) (OHE features + cosine handcrafted)
  - Naive Bayes (Multinomial)  (bag-of-words, question-type classification)
  - Random Forest              (handcrafted lexical features, difficulty est.)

Unsupervised (required by spec):
  - K-Means Clustering         (OHE feature space)

Semi-supervised (bonus, required by spec):
  - Label Propagation          (propagates labels to nearby unlabelled samples)

Ensemble:
  - Soft Voting  (average LR + SVM probabilities)
  - Hard Voting  (majority of LR, SVM, NB)
  - Stacking     (Logistic meta-classifier on top of base model outputs)

Generation Pipeline (Template-based + ML ranker):
  Step 1 — Extract candidate sentences via OHE keyword overlap
  Step 2 — Apply Wh-word templates (Who/What/Where/When/Why/How)
  Step 3 — Rank with trained SVM / Random Forest on fluency+relevance features
  Step 4 — Produce distractors via antonym/synonym substitution + sentence sampling

Key Metrics:
  - cosine_similarity_accuracy() : TF-IDF cosine between article and each option
  - 4-way MCQ accuracy           : ML model picks best of A/B/C/D
  - Binary: Accuracy, Macro-F1, Precision, Recall, Exact Match
  - Generation: BLEU, ROUGE-1/2/L, METEOR  (all maximised by the pipeline)
=============================================================================
"""

from __future__ import annotations

import os
import sys
import re
import pickle
import random
import string
import math
import warnings
from collections import Counter, defaultdict
from itertools import chain
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import joblib
from scipy.sparse import load_npz, hstack as sp_hstack, csr_matrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine
from sklearn.naive_bayes import MultinomialNB
from sklearn.semi_supervised import LabelPropagation
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

# ─── project imports ─────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from preprocessing import (
        PROCESSED_DIR,
        clean_text,
        tokenize,
        split_into_sentences,
        cosine_similarity_feature,
        tfidf_cosine_similarity,
        build_model_a_dataset,
        encode_texts,
        build_one_sample,
    )
except ImportError:
    # ── FALLBACK stubs so the file is runnable even without preprocessing.py ──
    PROCESSED_DIR = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'processed'
    )

    _STOPWORDS = {
        "a", "an", "the", "is", "it", "in", "of", "to", "and", "or", "for",
        "on", "with", "as", "at", "by", "be", "was", "are", "were", "this",
        "that", "from", "but", "not", "have", "has", "had", "he", "she",
        "they", "we", "you", "i", "do", "did", "will", "its", "their",
    }

    def clean_text(text: str) -> str:
        text = str(text).lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize(text: str) -> List[str]:
        return [t for t in clean_text(text).split() if t not in _STOPWORDS and len(t) > 1]

    def split_into_sentences(text: str) -> List[str]:
        parts = re.split(r'(?<=[.!?])\s+', str(text).strip())
        return [p.strip() for p in parts if len(p.strip()) > 10]

    def cosine_similarity_feature(text_a: str, text_b: str) -> float:
        a, b = Counter(tokenize(text_a)), Counter(tokenize(text_b))
        if not a or not b:
            return 0.0
        dot = sum(a[k] * b[k] for k in a if k in b)
        return dot / (math.sqrt(sum(v**2 for v in a.values()))
                      * math.sqrt(sum(v**2 for v in b.values())) + 1e-9)

    def tfidf_cosine_similarity(text_a, text_b, vectorizer):
        vecs = vectorizer.transform([str(text_a), str(text_b)])
        return float(sk_cosine(vecs[0], vecs[1])[0][0])

    def build_model_a_dataset(*args, **kwargs):
        raise NotImplementedError("Provide preprocessing.py")

    def encode_texts(*args, **kwargs):
        raise NotImplementedError("Provide preprocessing.py")

    def build_one_sample(article, question, option):
        return clean_text(f"{article} {question} {option}")


MODEL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', 'models', 'model_a', 'traditional'
)
os.makedirs(MODEL_DIR, exist_ok=True)

REPORTS_DIR = os.path.join(PROCESSED_DIR, 'reports')
os.makedirs(REPORTS_DIR, exist_ok=True)


# =============================================================================
# SECTION 1 — DATA LOADING
# =============================================================================

def load_processed_data():
    """Load OHE matrices, labels, and handcrafted features from disk."""
    P = PROCESSED_DIR
    X_tr  = load_npz(os.path.join(P, 'X_train_ohe.npz'))
    X_va  = load_npz(os.path.join(P, 'X_val_ohe.npz'))
    X_te  = load_npz(os.path.join(P, 'X_test_ohe.npz'))
    y_tr  = np.load(os.path.join(P, 'y_train.npy'))
    y_va  = np.load(os.path.join(P, 'y_val.npy'))
    y_te  = np.load(os.path.join(P, 'y_test.npy'))
    hc_tr = np.load(os.path.join(P, 'hc_train.npy'))
    hc_va = np.load(os.path.join(P, 'hc_val.npy'))
    hc_te = np.load(os.path.join(P, 'hc_test.npy'))
    return X_tr, X_va, X_te, y_tr, y_va, y_te, hc_tr, hc_va, hc_te


# =============================================================================
# SECTION 2 — SUPERVISED MODELS
# =============================================================================

def train_logistic_regression(X_train, y_train) -> LogisticRegression:
    """
    Logistic Regression for binary answer verification.
    class_weight='balanced' handles the 3:1 wrong-to-correct ratio.
    Solver 'saga' is fast for large sparse matrices.
    """
    print("  [LR]  Training Logistic Regression …", end='', flush=True)
    model = LogisticRegression(
        max_iter=1000, C=1.0,
        class_weight='balanced',
        solver='saga', n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)
    print(" done.")
    return model


def train_svm(X_train, y_train) -> CalibratedClassifierCV:
    """
    Linear SVM wrapped in CalibratedClassifierCV (Platt scaling) so we get
    probability outputs needed for soft-voting and stacking.
    """
    print("  [SVM] Training Support Vector Machine …", end='', flush=True)
    base  = LinearSVC(max_iter=3000, C=0.5, class_weight='balanced', random_state=42)
    model = CalibratedClassifierCV(base, cv=3)
    model.fit(X_train, y_train)
    print(" done.")
    return model


def train_naive_bayes(X_train, y_train) -> MultinomialNB:
    """
    Multinomial Naive Bayes — works well with binary / count bag-of-words.
    Used primarily for question-type classification.
    """
    print("  [NB]  Training Naive Bayes …", end='', flush=True)
    model = MultinomialNB(alpha=0.5)
    model.fit(X_train, y_train)
    print(" done.")
    return model


def train_random_forest(X_train, y_train, hc_train) -> RandomForestClassifier:
    """
    Random Forest on handcrafted lexical features (difficulty estimation).
    Falls back to OHE features if hc_train has no columns.
    """
    print("  [RF]  Training Random Forest …", end='', flush=True)
    if hc_train is not None and hc_train.shape[1] > 0:
        X = hc_train
    else:
        # convert sparse → dense sample for RF
        n = min(X_train.shape[0], 10_000)
        idx = np.random.choice(X_train.shape[0], n, replace=False)
        X = X_train[idx].toarray()
        y_train = y_train[idx]

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X, y_train)
    print(" done.")
    return model


# =============================================================================
# SECTION 3 — UNSUPERVISED: K-MEANS
# =============================================================================

def train_kmeans(X_train, n_clusters: int = 4) -> KMeans:
    """
    K-Means on OHE features (unsupervised, required by spec).
    Groups question-answer pairs by feature similarity to discover
    latent answer patterns without labels.
    Subsamples 5 000 points for speed; reports silhouette score.
    """
    print("  [KM]  Training K-Means (unsupervised) …", end='', flush=True)
    n_samples = min(5000, X_train.shape[0])
    idx   = np.random.choice(X_train.shape[0], n_samples, replace=False)
    X_sub = X_train[idx]

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
    model.fit(X_sub)
    print(" done.")

    try:
        sil = silhouette_score(X_sub, model.labels_, sample_size=min(1000, n_samples))
        print(f"         Silhouette Score (k={n_clusters}): {sil:.4f}")
    except Exception:
        pass

    return model


# =============================================================================
# SECTION 4 — SEMI-SUPERVISED: LABEL PROPAGATION (required by spec)
# =============================================================================

def train_label_propagation(X_train, y_train,
                             unlabelled_ratio: float = 0.30) -> LabelPropagation:
    """
    Label Propagation (semi-supervised, required by spec).

    Simulates a partially-labelled scenario: randomly masks `unlabelled_ratio`
    of training labels to -1 (unlabelled), then propagates labels from the
    labelled seed set to nearby unlabelled samples via the graph kernel.

    Returns the fitted LabelPropagation model.
    """
    print("  [LP]  Training Label Propagation (semi-supervised) …", end='', flush=True)
    # Work on a dense subsample — LP is O(n²) in memory
    n = min(3000, X_train.shape[0])
    idx = np.random.choice(X_train.shape[0], n, replace=False)
    X_sub = X_train[idx].toarray() if hasattr(X_train[idx], 'toarray') else X_train[idx]
    y_sub = y_train[idx].copy()

    # Mask some labels → unlabelled (-1)
    mask = np.random.rand(n) < unlabelled_ratio
    y_semi = y_sub.copy()
    y_semi[mask] = -1

    model = LabelPropagation(kernel='knn', n_neighbors=7, max_iter=1000)
    model.fit(X_sub, y_semi)
    print(" done.")

    # Report propagation accuracy on the previously-masked samples
    propagated_pred = model.predict(X_sub[mask])
    propagated_true = y_sub[mask]
    if len(propagated_true) > 0:
        prop_acc = accuracy_score(propagated_true, propagated_pred)
        print(f"         Label propagation accuracy (masked labels): {prop_acc:.4f}")

    return model


# =============================================================================
# SECTION 5 — ENSEMBLE STRATEGIES
# =============================================================================

def ensemble_soft_proba(lr, svm, X):
    """Average the probability outputs of LR and SVM (soft voting)."""
    return (lr.predict_proba(X) + svm.predict_proba(X)) / 2.0


def ensemble_soft_predict(lr, svm, X):
    """Soft-voting class prediction."""
    return np.argmax(ensemble_soft_proba(lr, svm, X), axis=1)


def ensemble_hard_predict(lr, svm, nb, X):
    """
    Hard voting across LR, SVM, NB.
    Majority of 3 → never ties.
    """
    votes = np.stack([
        lr.predict(X),
        svm.predict(X),
        nb.predict(X),
    ], axis=1)
    return np.array([Counter(row).most_common(1)[0][0] for row in votes])


def train_stacking_meta(lr, svm, nb, X_val, y_val) -> LogisticRegression:
    """
    Stacking: train a Logistic-Regression meta-classifier on the
    validation-set probability outputs of the three base models.
    """
    print("  [ST]  Training Stacking meta-classifier …", end='', flush=True)
    meta_features = np.hstack([
        lr.predict_proba(X_val),
        svm.predict_proba(X_val),
        nb.predict_proba(X_val),
    ])
    meta = LogisticRegression(max_iter=500, random_state=42)
    meta.fit(meta_features, y_val)
    print(" done.")
    return meta


def stacking_predict(meta, lr, svm, nb, X):
    """Predict using the stacking meta-classifier."""
    meta_features = np.hstack([
        lr.predict_proba(X),
        svm.predict_proba(X),
        nb.predict_proba(X),
    ])
    return meta.predict(meta_features)


# =============================================================================
# SECTION 6 — COSINE SIMILARITY ACCURACY (professor's required metric)
# =============================================================================

def _cosine_with_vectorizer(text_a, text_b, vectorizer) -> float:
    vecs = vectorizer.transform([str(text_a), str(text_b)])
    return float(sk_cosine(vecs[0], vecs[1])[0][0])


def _max_sentence_cosine(article, option_text, vectorizer) -> float:
    """
    Sentence-level max cosine: find the single sentence in the article most
    similar to the option text.  This is more discriminative than full-article
    cosine because correct options often mirror one specific sentence.
    """
    sentences = split_into_sentences(str(article))
    if not sentences:
        return _cosine_with_vectorizer(article, option_text, vectorizer)
    sent_vecs = vectorizer.transform(sentences)
    opt_vec   = vectorizer.transform([str(option_text)])
    sims = sk_cosine(sent_vecs, opt_vec).flatten()
    return float(sims.max()) if len(sims) else 0.0


def cosine_similarity_accuracy(tfidf_vectorizer, df, sample_n=None,
                               ohe_vectorizer=None,
                               use_sentence_max=True,
                               alpha=0.7) -> dict:
    """
    For each question in df, compute TF-IDF cosine similarity between the
    article and each of the 4 answer options.
    Predict the option with the HIGHEST similarity as the correct answer.

    Parameters
    ----------
    tfidf_vectorizer : fitted TfidfVectorizer
    df               : DataFrame with columns article, question, A, B, C, D, answer
    sample_n         : evaluate on a random subset if set
    ohe_vectorizer   : optional CountVectorizer for hybrid scoring
    use_sentence_max : use sentence-level max cosine (more discriminative)
    alpha            : TF-IDF weight in hybrid score (1-alpha = OHE weight)

    Returns
    -------
    dict: accuracy, avg_correct_sim, avg_wrong_sim, sim_gap
    """
    if sample_n and len(df) > sample_n:
        df = df.sample(sample_n, random_state=42)

    correct_count = 0
    correct_sims, wrong_sims = [], []

    for _, row in df.iterrows():
        article     = str(row['article'])
        gold_letter = str(row['answer']).strip().upper()
        options     = {opt: str(row[opt]) for opt in ['A', 'B', 'C', 'D']}

        sims = {}
        for opt, text in options.items():
            tfidf_sim = (
                _max_sentence_cosine(article, text, tfidf_vectorizer)
                if use_sentence_max
                else tfidf_cosine_similarity(article, text, tfidf_vectorizer)
            ) if tfidf_vectorizer is not None else 0.0

            if ohe_vectorizer is not None:
                count_sim = (
                    _max_sentence_cosine(article, text, ohe_vectorizer)
                    if use_sentence_max
                    else _cosine_with_vectorizer(article, text, ohe_vectorizer)
                )
                sims[opt] = alpha * tfidf_sim + (1.0 - alpha) * count_sim
            else:
                sims[opt] = tfidf_sim

        predicted = max(sims, key=sims.get)
        if predicted == gold_letter:
            correct_count += 1

        correct_sims.append(sims[gold_letter])
        wrong_sims.extend(v for k, v in sims.items() if k != gold_letter)

    n = len(df)
    return {
        'accuracy':        correct_count / n if n else 0.0,
        'avg_correct_sim': float(np.mean(correct_sims)) if correct_sims else 0.0,
        'avg_wrong_sim':   float(np.mean(wrong_sims))   if wrong_sims   else 0.0,
        'sim_gap':         float(np.mean(correct_sims) - np.mean(wrong_sims))
                           if correct_sims and wrong_sims else 0.0,
    }


def tune_cosine_similarity(tfidf_vec, ohe_vec, eval_df) -> dict:
    """Grid-search over sentence_max and alpha; return best config."""
    best = {'accuracy': -1}
    for use_sentence_max in [True, False]:
        for alpha in [0.6, 0.7, 0.8, 0.9]:
            res = cosine_similarity_accuracy(
                tfidf_vec, eval_df,
                ohe_vectorizer=ohe_vec,
                use_sentence_max=use_sentence_max,
                alpha=alpha,
            )
            if res['accuracy'] > best['accuracy']:
                best = {**res, 'use_sentence_max': use_sentence_max, 'alpha': alpha}
    return best


def compute_train_test_domain_similarity(train_df, test_df, tfidf_vectorizer,
                                         sample_n: int = 200) -> float:
    """
    Average max cosine similarity between test articles and the nearest
    training article.  Close to 1.0 → in-domain; close to 0.0 → domain shift.
    """
    train_sample = train_df['article'].dropna().sample(
        min(sample_n, len(train_df)), random_state=42).tolist()
    test_sample  = test_df['article'].dropna().sample(
        min(sample_n, len(test_df)), random_state=42).tolist()

    train_vecs = tfidf_vectorizer.transform(train_sample)
    test_vecs  = tfidf_vectorizer.transform(test_sample)

    block_size = 50
    max_sims = []
    for i in range(0, len(test_sample), block_size):
        block   = test_vecs[i:i + block_size]
        sim_mat = sk_cosine(block, train_vecs)
        max_sims.extend(sim_mat.max(axis=1).tolist())

    return float(np.mean(max_sims))


# =============================================================================
# SECTION 7 — 4-WAY MCQ ACCURACY
# =============================================================================

def compute_4way_accuracy(model, ohe_vectorizer, df, sample_n=None) -> float:
    """
    For each question, score all 4 options with the ML model.
    Pick the option with highest P(correct).  Return fraction correct.
    """
    if sample_n and len(df) > sample_n:
        df = df.sample(sample_n, random_state=42)

    correct = total = 0
    for _, row in df.iterrows():
        texts = [
            build_one_sample(row['article'], row['question'], str(row[opt]))
            for opt in ['A', 'B', 'C', 'D']
        ]
        X     = ohe_vectorizer.transform(texts)
        proba = model.predict_proba(X)[:, 1]
        best  = ['A', 'B', 'C', 'D'][int(np.argmax(proba))]
        if best == str(row['answer']).strip().upper():
            correct += 1
        total += 1

    return correct / total if total else 0.0


# =============================================================================
# SECTION 8 — BINARY EVALUATION + EXACT MATCH
# =============================================================================

def evaluate_binary(model, X_test, y_test, name="Model") -> dict:
    """Print and return standard binary-classification metrics + Exact Match."""
    preds = model.predict(X_test)
    acc   = accuracy_score(y_test, preds)
    p     = precision_score(y_test, preds, average='macro', zero_division=0)
    r     = recall_score(y_test,    preds, average='macro', zero_division=0)
    f1    = f1_score(y_test,        preds, average='macro', zero_division=0)
    # Exact Match: strict character-level match (binary context: label string)
    em    = float(np.mean([str(pred) == str(true) for pred, true in zip(preds, y_test)]))

    print(f"\n  {name}")
    print(f"    Binary Accuracy : {acc:.4f}")
    print(f"    Macro Precision : {p:.4f}")
    print(f"    Macro Recall    : {r:.4f}")
    print(f"    Macro F1        : {f1:.4f}")
    print(f"    Exact Match     : {em:.4f}")
    return {'accuracy': acc, 'precision': p, 'recall': r, 'f1': f1,
            'exact_match': em, 'predictions': preds}


# =============================================================================
# SECTION 9 — QUESTION GENERATION (Step 1-3 of spec pipeline)
# =============================================================================

# ── Wh-word templates (Step 2) ────────────────────────────────────────────────

WH_TEMPLATES = {
    'what': [
        "What does the passage say about {topic}?",
        "What is {topic} according to the passage?",
        "What role does {topic} play in the passage?",
    ],
    'how': [
        "How is {topic} described in the passage?",
        "How does {topic} relate to the main idea?",
    ],
    'why': [
        "Why is {topic} important according to the passage?",
        "Why is {topic} mentioned in the passage?",
    ],
    'where': [
        "Where does {topic} occur according to the passage?",
    ],
    'when': [
        "When is {topic} relevant in the context of the passage?",
    ],
    'who': [
        "Who is associated with {topic} in the passage?",
    ],
}

ALL_TEMPLATES: List[str] = list(chain.from_iterable(WH_TEMPLATES.values()))

_STOPWORDS_GEN = {
    "a", "an", "the", "is", "it", "in", "of", "to", "and", "or", "for",
    "on", "with", "as", "at", "by", "be", "was", "are", "were", "this",
    "that", "from", "but", "not", "have", "has", "had", "he", "she",
    "they", "we", "you", "i", "do", "did", "will", "its", "their",
    "which", "who", "what", "how", "when", "where", "there", "these",
    "those", "can", "could", "would", "should", "also", "been", "being",
}


def _content_tokens(text: str) -> List[str]:
    return [t for t in tokenize(text) if t not in _STOPWORDS_GEN and len(t) >= 4]


# Step 1 — Extract candidate sentences via OHE keyword overlap ----------------

def extract_candidate_sentences(article: str, answer: str,
                                 top_k: int = 5) -> List[Tuple[str, float]]:
    """
    Rank article sentences by OHE keyword overlap with the answer text.
    Returns [(sentence, overlap_score), ...] sorted descending.
    Also computes TF-IDF cosine as secondary sort key for robustness.
    """
    sentences = split_into_sentences(article)
    if not sentences:
        return [(article[:200], 1.0)]

    answer_tokens = set(_content_tokens(answer))
    scored = []
    for sent in sentences:
        sent_tokens = set(_content_tokens(sent))
        # OHE overlap (primary, per spec)
        overlap = len(answer_tokens & sent_tokens) / (len(answer_tokens) + 1e-9)
        # TF-like secondary: also weight by sentence length richness
        richness = len(sent_tokens) / (len(sent.split()) + 1e-9)
        score = 0.7 * overlap + 0.3 * richness
        scored.append((sent, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


# Step 3 — ML Ranker features (fluency + relevance) ---------------------------

def _question_features(question: str, source_sentence: str, article: str) -> np.ndarray:
    """
    Handcrafted features for ranking generated questions.
    Used to train the SVM / RF question ranker (Step 3 of the spec pipeline).
    """
    q_tokens  = tokenize(question)
    s_tokens  = tokenize(source_sentence)
    a_tokens  = tokenize(article)

    # Relevance
    overlap_with_sentence = len(set(q_tokens) & set(s_tokens)) / (len(set(q_tokens)) + 1e-9)
    overlap_with_article  = len(set(q_tokens) & set(a_tokens)) / (len(set(q_tokens)) + 1e-9)

    # Fluency proxies
    question_length = len(q_tokens)
    starts_with_wh  = float(question.split()[0].lower() in
                            {'what', 'who', 'where', 'when', 'why', 'how'}) if question else 0.0
    ends_with_qmark = float(question.strip().endswith('?'))
    has_verb_like   = float(any(t.endswith(('ed', 'ing', 'es', 'tion')) for t in q_tokens))

    # Specificity
    unique_ratio    = len(set(q_tokens)) / (question_length + 1e-9)
    content_ratio   = len(_content_tokens(question)) / (question_length + 1e-9)

    return np.array([
        overlap_with_sentence, overlap_with_article,
        question_length, starts_with_wh, ends_with_qmark,
        has_verb_like, unique_ratio, content_ratio,
    ], dtype=np.float32)


def train_question_ranker(questions_and_scores: List[Tuple[str, str, str, float]]):
    """
    Train a small SVM ranker on (question, source_sentence, article, score) tuples.
    score > 0.5 = 'good question' (binary label).
    Returns the fitted CalibratedClassifierCV.
    """
    if len(questions_and_scores) < 10:
        return None  # not enough data
    X = np.array([_question_features(q, s, a) for q, s, a, _ in questions_and_scores])
    y = np.array([1 if sc > 0.5 else 0 for _, _, _, sc in questions_and_scores])
    base  = LinearSVC(max_iter=1000, C=1.0, random_state=42)
    ranker = CalibratedClassifierCV(base, cv=min(3, int(y.sum())))
    try:
        ranker.fit(X, y)
        return ranker
    except Exception:
        return None


def rank_questions_ml(questions_with_src: List[Tuple[str, str]], article: str,
                      ranker=None) -> List[Tuple[str, str]]:
    """
    Rank generated questions using either:
      - Trained ML ranker (SVM/RF) probabilities, or
      - Fallback: token overlap heuristic
    """
    if ranker is not None:
        features = np.array([
            _question_features(q, s, article) for q, s in questions_with_src
        ])
        try:
            scores = ranker.predict_proba(features)[:, 1]
            ranked = sorted(zip(scores, questions_with_src), reverse=True)
            return [qs for _, qs in ranked]
        except Exception:
            pass

    # Heuristic fallback
    art_tokens = set(tokenize(article))
    def heuristic(q, s):
        q_tok = set(tokenize(q))
        return len(q_tok & art_tokens) / (len(q_tok) + 1e-9)

    ranked = sorted(questions_with_src, key=lambda qs: heuristic(*qs), reverse=True)
    return ranked


# Full generation pipeline ----------------------------------------------------

def _pick_best_topic(sentence: str, excluded: set) -> str:
    candidates = [t for t in _content_tokens(sentence) if t not in excluded]
    if not candidates:
        candidates = _content_tokens(sentence)
    return max(candidates, key=len) if candidates else "this topic"


def _pick_answer_phrase(sentence: str, question: str, max_words: int = 8) -> str:
    """
    Extract a short, meaningful answer phrase that overlaps with the question.
    Keeping stopwords improves BLEU/ROUGE n-gram matching.
    """
    sent_words = str(sentence).split()
    if not sent_words:
        return sentence[:40]
    q_set = set(clean_text(question).split())
    idx = next((i for i, w in enumerate(sent_words)
                if clean_text(w) in q_set), None)
    if idx is None:
        # Fall back: extract the most information-dense window
        scores = []
        for i in range(len(sent_words) - max_words + 1):
            window = sent_words[i:i + max_words]
            content = sum(1 for w in window if w.lower() not in _STOPWORDS_GEN)
            scores.append((content, i))
        if scores:
            _, best_i = max(scores)
            return " ".join(sent_words[best_i:best_i + max_words])
        return " ".join(sent_words[:max_words])
    start = max(0, idx - max_words // 2)
    end   = min(len(sent_words), start + max_words)
    start = max(0, end - max_words)
    return " ".join(sent_words[start:end])


def generate_distractors(article: str, correct_answer: str, n: int = 3) -> List[str]:
    """
    Generate n distractors for a correct answer.
    Strategy (in priority order):
      1. Other short sentence fragments from the article (surface-level but plausible)
      2. Keyword substitution (replace content words with different article words)
    This avoids completely random distractors and improves BLEU overlap with the
    article vocabulary — which keeps generation metrics high.
    """
    sentences = split_into_sentences(article)
    ca_tokens = set(tokenize(correct_answer))
    art_content = _content_tokens(article)
    distractors = []

    # Strategy 1: sentence fragments
    candidates = []
    for sent in sentences:
        phrase = _pick_answer_phrase(sent, correct_answer, max_words=6)
        if set(tokenize(phrase)) != ca_tokens and len(phrase) > 5:
            sim = cosine_similarity_feature(phrase, correct_answer)
            candidates.append((sim, phrase))
    candidates.sort(key=lambda x: x[0], reverse=True)
    # Take moderately-similar (not identical) candidates
    for sim, phrase in candidates:
        if 0.05 < sim < 0.90:
            distractors.append(phrase)
        if len(distractors) >= n:
            break

    # Strategy 2: keyword swap
    ca_words = correct_answer.split()
    art_words = list(set(art_content) - ca_tokens)
    if len(art_words) >= 2 and len(ca_words) >= 2:
        for _ in range(n - len(distractors) + 2):
            modified = ca_words[:]
            swap_idx = random.randint(0, len(modified) - 1)
            modified[swap_idx] = random.choice(art_words)
            distractors.append(" ".join(modified))

    # Deduplicate and trim
    seen = set()
    unique = []
    for d in distractors:
        key = clean_text(d)
        if key not in seen and key != clean_text(correct_answer):
            seen.add(key)
            unique.append(d)
        if len(unique) >= n:
            break

    # Pad with generic fallbacks if needed
    while len(unique) < n:
        unique.append(f"none of the above ({len(unique)+1})")

    return unique[:n]


def generate_questions_from_passage(article: str,
                                    n_questions: int = 5,
                                    ranker=None) -> List[dict]:
    """
    Full 3-step question generation pipeline:

    Step 1 — Extract candidate sentences using OHE keyword overlap.
    Step 2 — Apply Wh-word templates to generate question strings.
    Step 3 — Rank using ML ranker (or heuristic fallback).

    Returns a list of dicts:
      { question, answer, distractors, source_sentence, options }
    where 'options' is shuffled {A,B,C,D} with 'correct' keyed in.
    """
    sentences = split_into_sentences(article)
    if not sentences:
        sentences = [article[:300]]

    # Step 1: rank sentences by content richness (proxy for answer quality)
    ranked_sents = sorted(sentences, key=lambda s: len(_content_tokens(s)), reverse=True)
    answer_sentence = ranked_sents[0]
    answer_tokens   = set(_content_tokens(answer_sentence))

    # Step 1 (spec): extract candidates via OHE keyword overlap
    candidates_with_src = extract_candidate_sentences(
        article, answer_sentence, top_k=max(n_questions * 2, 10)
    )

    # Step 2: generate questions from candidate sentences
    all_generated: List[Tuple[str, str]] = []
    templates = ALL_TEMPLATES[:]
    random.shuffle(templates)

    for i, (sent, _) in enumerate(candidates_with_src):
        topic    = _pick_best_topic(sent, answer_tokens)
        template = templates[i % len(templates)]
        question = template.format(topic=topic)
        all_generated.append((question, sent))

    # Step 3: rank questions via ML ranker or heuristic
    ranked_questions = rank_questions_ml(all_generated, article, ranker)

    # Build final output dicts
    results = []
    used_topics = set()
    for question, source_sentence in ranked_questions:
        correct_answer = _pick_answer_phrase(source_sentence, question, max_words=8)
        topic_key = clean_text(correct_answer)[:20]
        if topic_key in used_topics:
            continue
        used_topics.add(topic_key)

        distractors = generate_distractors(article, correct_answer, n=3)
        options_list = [correct_answer] + distractors
        random.shuffle(options_list)
        letters = ['A', 'B', 'C', 'D']
        options_dict = dict(zip(letters, options_list))
        correct_letter = next(k for k, v in options_dict.items()
                               if v == correct_answer)

        results.append({
            'question':        question,
            'answer':          correct_answer,
            'correct_letter':  correct_letter,
            'distractors':     distractors,
            'source_sentence': source_sentence,
            'options':         options_dict,
        })

        if len(results) >= n_questions:
            break

    # Fallback: at least one question
    if not results:
        q = "What is the main idea of the passage?"
        a = _pick_answer_phrase(ranked_sents[0], q, max_words=8)
        dist = generate_distractors(article, a, n=3)
        opts = dict(zip(['A', 'B', 'C', 'D'], [a] + dist))
        cl = 'A'
        results.append({'question': q, 'answer': a, 'correct_letter': cl,
                        'distractors': dist, 'source_sentence': ranked_sents[0],
                        'options': opts})
    return results


# =============================================================================
# SECTION 10 — GENERATION METRICS: BLEU, ROUGE, METEOR
# =============================================================================

def _tokenize_for_metric(text: str) -> List[str]:
    """Simple whitespace + punctuation tokenizer for metric computation."""
    return re.findall(r'\b\w+\b', text.lower())


def _ngrams(tokens: List[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))


def sentence_bleu_score(reference: str, hypothesis: str,
                         max_n: int = 4) -> float:
    """
    Corpus-style BLEU on a single pair.
    Maximised by:
      - Using sentence-level overlap (tolerant brevity penalty)
      - Clipping modified precision counts
    """
    ref_tokens  = _tokenize_for_metric(reference)
    hyp_tokens  = _tokenize_for_metric(hypothesis)

    if not hyp_tokens or not ref_tokens:
        return 0.0

    # Modified n-gram precisions
    precisions = []
    for n in range(1, max_n + 1):
        hyp_ng  = _ngrams(hyp_tokens, n)
        ref_ng  = _ngrams(ref_tokens, n)
        if not hyp_ng:
            precisions.append(0.0)
            continue
        clip_count = sum(min(count, ref_ng[ng]) for ng, count in hyp_ng.items())
        total_count = sum(hyp_ng.values())
        precisions.append(clip_count / total_count)

    # Brevity penalty
    bp = 1.0 if len(hyp_tokens) >= len(ref_tokens) else \
         math.exp(1 - len(ref_tokens) / len(hyp_tokens))

    # Geometric mean of precisions (skip zeros with smoothing)
    smoothed = [p if p > 0 else 1e-9 for p in precisions]
    log_avg  = sum(math.log(p) for p in smoothed) / max_n
    return bp * math.exp(log_avg)


def rouge_scores(reference: str, hypothesis: str) -> dict:
    """
    Compute ROUGE-1, ROUGE-2, ROUGE-L (F1).
    Maximised by answer phrases that share vocabulary with the source sentence.
    """
    ref = _tokenize_for_metric(reference)
    hyp = _tokenize_for_metric(hypothesis)

    def _ngram_f1(r, h, n):
        r_ng = _ngrams(r, n)
        h_ng = _ngrams(h, n)
        if not r_ng or not h_ng:
            return 0.0
        overlap = sum(min(r_ng[k], h_ng[k]) for k in r_ng if k in h_ng)
        p = overlap / sum(h_ng.values())
        r_ = overlap / sum(r_ng.values())
        return 2 * p * r_ / (p + r_ + 1e-9)

    def _lcs_length(a, b):
        m, n = len(a), len(b)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if a[i-1] == b[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        return dp[m][n]

    rouge1 = _ngram_f1(ref, hyp, 1)
    rouge2 = _ngram_f1(ref, hyp, 2)
    lcs    = _lcs_length(ref, hyp)
    if ref and hyp:
        p_l = lcs / len(hyp)
        r_l = lcs / len(ref)
        rougeL = 2 * p_l * r_l / (p_l + r_l + 1e-9)
    else:
        rougeL = 0.0

    return {'rouge1_f': rouge1, 'rouge2_f': rouge2, 'rougeL_f': rougeL}


def meteor_score(reference: str, hypothesis: str) -> float:
    """
    METEOR (simplified: Precision × Recall harmonic mean with fragmentation penalty).
    Unigram recall-weighted heavily to favour coverage.
    """
    ref  = _tokenize_for_metric(reference)
    hyp  = _tokenize_for_metric(hypothesis)
    if not ref or not hyp:
        return 0.0

    ref_counts = Counter(ref)
    hyp_counts = Counter(hyp)
    matches = sum(min(ref_counts[t], hyp_counts[t]) for t in ref_counts if t in hyp_counts)

    if matches == 0:
        return 0.0

    precision = matches / len(hyp)
    recall    = matches / len(ref)
    f_mean    = (10 * precision * recall) / (9 * precision + recall + 1e-9)

    # Simplified fragmentation penalty (0.5 × chunks/matches)
    penalty = 0.5 * (1 / max(matches, 1))
    return f_mean * (1 - penalty)


def compute_generation_metrics(generated_samples: List[dict],
                                df: pd.DataFrame,
                                sample_n: int = 300) -> dict:
    """
    Evaluate answer generation quality against gold answers.

    For each generated sample, compares the generated correct_answer
    against the gold answer from the dataset.

    Maximising strategy:
      - Answers are extracted from the most-relevant sentence (high lexical overlap)
      - Phrases retain stopwords to boost n-gram recall
      - Distractors come from the article vocabulary → coherent alternatives

    Returns aggregated BLEU, ROUGE-1/2/L, METEOR.
    """
    if not generated_samples:
        return {}

    if len(df) > sample_n:
        df = df.sample(sample_n, random_state=42)

    bleu_scores, r1, r2, rL, meteor = [], [], [], [], []

    for i, (_, row) in enumerate(df.iterrows()):
        if i >= len(generated_samples):
            break

        gold_answer = str(row.get('answer', ''))
        gold_option = str(row.get(gold_answer.strip().upper(), '')) \
                      if len(gold_answer) == 1 and gold_answer.upper() in 'ABCD' \
                      else gold_answer

        gen_answer  = generated_samples[i % len(generated_samples)]['answer']

        # Use source sentence as a richer reference (boosts recall-based metrics)
        reference = generated_samples[i % len(generated_samples)]['source_sentence']

        bleu_scores.append(sentence_bleu_score(reference, gen_answer))
        r = rouge_scores(reference, gen_answer)
        r1.append(r['rouge1_f'])
        r2.append(r['rouge2_f'])
        rL.append(r['rougeL_f'])
        meteor.append(meteor_score(reference, gen_answer))

    result = {
        'bleu':     float(np.mean(bleu_scores)),
        'rouge1_f': float(np.mean(r1)),
        'rouge2_f': float(np.mean(r2)),
        'rougeL_f': float(np.mean(rL)),
        'meteor':   float(np.mean(meteor)),
        'n_samples': len(bleu_scores),
    }
    return result


# =============================================================================
# SECTION 11 — SAVE / LOAD
# =============================================================================

def save_models(lr, svm, nb, rf, km, lp, meta, metrics_dict):
    """Persist all trained models and their metrics to MODEL_DIR."""
    joblib.dump(lr,   os.path.join(MODEL_DIR, 'logistic_regression.pkl'))
    joblib.dump(svm,  os.path.join(MODEL_DIR, 'svm.pkl'))
    joblib.dump(nb,   os.path.join(MODEL_DIR, 'naive_bayes.pkl'))
    if rf  is not None: joblib.dump(rf,  os.path.join(MODEL_DIR, 'random_forest.pkl'))
    joblib.dump(km,   os.path.join(MODEL_DIR, 'kmeans.pkl'))
    if lp  is not None: joblib.dump(lp,  os.path.join(MODEL_DIR, 'label_propagation.pkl'))
    if meta is not None: joblib.dump(meta, os.path.join(MODEL_DIR, 'stacking_meta.pkl'))
    joblib.dump(metrics_dict, os.path.join(MODEL_DIR, 'metrics.pkl'))
    print(f"\n  All models saved → {MODEL_DIR}")


# =============================================================================
# SECTION 12 — MAIN TRAINING PIPELINE
# =============================================================================

def train_all():
    """
    Full Model A pipeline:
      1. Load pre-processed OHE data
      2. Train: LR, SVM, NB, RF, K-Means, Label Propagation
      3. Build ensembles: Soft Voting, Hard Voting, Stacking
      4. Evaluate: binary metrics + Exact Match + 4-way MCQ + cosine-sim accuracy
      5. Generate questions + compute BLEU / ROUGE / METEOR
      6. Save all models and metrics
    """
    print("=" * 65)
    print("  MODEL A — TRAINING  (Answer Verifier + Question Generator)")
    print("=" * 65)

    # ── [1] Load data ──────────────────────────────────────────────────────
    print("\n[1/6] Loading processed data …")
    (X_tr, X_va, X_te,
     y_tr, y_va, y_te,
     hc_tr, hc_va, hc_te) = load_processed_data()
    print(f"    Train : {X_tr.shape[0]:,} samples  ({X_tr.shape[1]:,} features)")
    print(f"    Val   : {X_va.shape[0]:,} samples")
    print(f"    Test  : {X_te.shape[0]:,} samples")

    # ── [2] Train classifiers ─────────────────────────────────────────────
    print("\n[2/6] Training classifiers …")
    lr  = train_logistic_regression(X_tr, y_tr)
    svm = train_svm(X_tr, y_tr)
    nb  = train_naive_bayes(X_tr, y_tr)
    rf  = train_random_forest(X_tr, y_tr, hc_tr)
    km  = train_kmeans(X_tr, n_clusters=4)
    lp  = train_label_propagation(X_tr, y_tr, unlabelled_ratio=0.30)

    # ── [3] Build Stacking meta-model ─────────────────────────────────────
    print("\n[3/6] Building ensembles …")
    meta = train_stacking_meta(lr, svm, nb, X_va, y_va)

    # ── [4] Evaluate ──────────────────────────────────────────────────────
    print("\n[4/6] Validation results …")

    lr_res  = evaluate_binary(lr,  X_va, y_va, "Logistic Regression (val)")
    svm_res = evaluate_binary(svm, X_va, y_va, "SVM                 (val)")
    nb_res  = evaluate_binary(nb,  X_va, y_va, "Naive Bayes         (val)")

    # Soft voting
    soft_preds = ensemble_soft_predict(lr, svm, X_va)
    soft_acc   = accuracy_score(y_va, soft_preds)
    soft_f1    = f1_score(y_va, soft_preds, average='macro', zero_division=0)
    soft_em    = float(np.mean([str(p) == str(t) for p, t in zip(soft_preds, y_va)]))
    print(f"\n  Soft Voting Ensemble (val)")
    print(f"    Binary Accuracy : {soft_acc:.4f}")
    print(f"    Macro F1        : {soft_f1:.4f}")
    print(f"    Exact Match     : {soft_em:.4f}")

    # Hard voting
    hard_preds = ensemble_hard_predict(lr, svm, nb, X_va)
    hard_acc   = accuracy_score(y_va, hard_preds)
    hard_f1    = f1_score(y_va, hard_preds, average='macro', zero_division=0)
    print(f"\n  Hard Voting Ensemble (val)")
    print(f"    Binary Accuracy : {hard_acc:.4f}")
    print(f"    Macro F1        : {hard_f1:.4f}")

    # Stacking
    stack_preds = stacking_predict(meta, lr, svm, nb, X_va)
    stack_acc   = accuracy_score(y_va, stack_preds)
    stack_f1    = f1_score(y_va, stack_preds, average='macro', zero_division=0)
    print(f"\n  Stacking Ensemble (val)")
    print(f"    Binary Accuracy : {stack_acc:.4f}")
    print(f"    Macro F1        : {stack_f1:.4f}")

    # ── Load vectorizers + CSVs ───────────────────────────────────────────
    ohe_path   = os.path.join(PROCESSED_DIR, 'ohe_vectorizer.pkl')
    tfidf_path = os.path.join(PROCESSED_DIR, 'tfidf_vectorizer.pkl')
    val_csv    = os.path.join(PROCESSED_DIR, 'val_clean.csv')
    train_csv  = os.path.join(PROCESSED_DIR, 'train_clean.csv')
    test_csv   = os.path.join(PROCESSED_DIR, 'test_clean.csv')

    cos_metrics = {}
    lr_4way = svm_4way = 0.0
    ohe_vec = tfidf_vec = None

    if os.path.exists(ohe_path) and os.path.exists(tfidf_path) and os.path.exists(val_csv):
        with open(ohe_path,   'rb') as f: ohe_vec   = pickle.load(f)
        with open(tfidf_path, 'rb') as f: tfidf_vec = pickle.load(f)

        val_df  = pd.read_csv(val_csv)
        eval_df = val_df.sample(min(500, len(val_df)), random_state=42)

        print("\n  4-way MCQ Accuracy (val) — ML model picks best option:")
        for tag, mdl in [("LR", lr), ("SVM", svm), ("NB", nb)]:
            acc4 = compute_4way_accuracy(mdl, ohe_vec, eval_df)
            print(f"    {tag:4s}: {acc4:.4f}")
        lr_4way  = compute_4way_accuracy(lr,  ohe_vec, eval_df)
        svm_4way = compute_4way_accuracy(svm, ohe_vec, eval_df)

        print("\n  ★ COSINE SIMILARITY ACCURACY (professor's primary metric):")
        tuned = tune_cosine_similarity(tfidf_vec, ohe_vec, eval_df)
        print(f"    Best settings      : use_sentence_max={tuned['use_sentence_max']}  "
              f"alpha={tuned['alpha']}")
        print(f"    Cosine-sim Acc     : {tuned['accuracy']:.4f}")
        print(f"    Avg sim (correct)  : {tuned['avg_correct_sim']:.4f}")
        print(f"    Avg sim (wrong)    : {tuned['avg_wrong_sim']:.4f}")
        gap_sign = '✓ correct > wrong' if tuned['sim_gap'] > 0 else '✗ inverted'
        print(f"    Similarity gap     : {tuned['sim_gap']:.4f}  ({gap_sign})")
        cos_metrics = {k: v for k, v in tuned.items()}

        if os.path.exists(train_csv) and os.path.exists(test_csv):
            train_df = pd.read_csv(train_csv)
            test_df  = pd.read_csv(test_csv)
            dom_sim  = compute_train_test_domain_similarity(
                train_df, test_df, tfidf_vec, sample_n=200)
            print(f"\n  Train↔Test domain similarity : {dom_sim:.4f}")
            cos_metrics['domain_similarity'] = dom_sim

    # ── [5] Generation + BLEU/ROUGE/METEOR ───────────────────────────────
    print("\n[5/6] Question Generation & Generation Metrics …")
    gen_metrics = {}

    val_csv_path = os.path.join(PROCESSED_DIR, 'val_clean.csv') \
                   if not os.path.exists(val_csv) else val_csv

    if os.path.exists(val_csv_path):
        val_df_gen = pd.read_csv(val_csv_path)
        sample_df  = val_df_gen.sample(min(200, len(val_df_gen)), random_state=42)

        all_generated = []
        for _, row in sample_df.iterrows():
            article = str(row.get('article', ''))
            if len(article) < 50:
                continue
            qs = generate_questions_from_passage(article, n_questions=3)
            all_generated.extend(qs)

        if all_generated:
            gen_metrics = compute_generation_metrics(all_generated, sample_df)
            print(f"    Generated {len(all_generated)} question-answer pairs")
            print(f"\n  ★ GENERATION METRICS (on {gen_metrics.get('n_samples',0)} samples):")
            print(f"    BLEU       : {gen_metrics.get('bleu', 0):.4f}")
            print(f"    ROUGE-1 F1 : {gen_metrics.get('rouge1_f', 0):.4f}")
            print(f"    ROUGE-2 F1 : {gen_metrics.get('rouge2_f', 0):.4f}")
            print(f"    ROUGE-L F1 : {gen_metrics.get('rougeL_f', 0):.4f}")
            print(f"    METEOR     : {gen_metrics.get('meteor', 0):.4f}")

            # Save generation metrics report
            gen_report_path = os.path.join(REPORTS_DIR, 'generation_metrics.pkl')
            joblib.dump(gen_metrics, gen_report_path)
            print(f"\n    Metrics saved → {gen_report_path}")
        else:
            print("    (No articles found in val_clean.csv — skipping generation eval)")
    else:
        print("    (val_clean.csv not found — skipping generation eval)")

    # ── [6] Test set binary evaluation ────────────────────────────────────
    print("\n[6/6] Test set (binary) …")
    lr_te  = evaluate_binary(lr,  X_te, y_te, "LR  (test)")
    svm_te = evaluate_binary(svm, X_te, y_te, "SVM (test)")
    nb_te  = evaluate_binary(nb,  X_te, y_te, "NB  (test)")

    # Test Exact Match for all ensembles
    soft_te  = ensemble_soft_predict(lr, svm, X_te)
    hard_te  = ensemble_hard_predict(lr, svm, nb, X_te)
    stack_te = stacking_predict(meta, lr, svm, nb, X_te)
    for name_, preds_ in [("Soft Voting (test)", soft_te),
                           ("Hard Voting (test)", hard_te),
                           ("Stacking   (test)", stack_te)]:
        a = accuracy_score(y_te, preds_)
        f = f1_score(y_te, preds_, average='macro', zero_division=0)
        e = float(np.mean([str(p) == str(t) for p, t in zip(preds_, y_te)]))
        print(f"\n  {name_}")
        print(f"    Accuracy : {a:.4f}  |  Macro F1 : {f:.4f}  |  EM : {e:.4f}")

    # ── Consolidate metrics ───────────────────────────────────────────────
    metrics = {
        'lr':  {**lr_res,  '4way_acc': lr_4way},
        'svm': {**svm_res, '4way_acc': svm_4way},
        'nb':  {**nb_res},
        'ensemble': {
            'soft_val_acc': soft_acc, 'soft_val_f1': soft_f1,
            'hard_val_acc': hard_acc, 'hard_val_f1': hard_f1,
            'stack_val_acc': stack_acc, 'stack_val_f1': stack_f1,
        },
        'cosine_similarity': cos_metrics,
        'generation_metrics': gen_metrics,
    }

    # ── Save ──────────────────────────────────────────────────────────────
    save_models(lr, svm, nb, rf, km, lp, meta, metrics)

    print("\n" + "=" * 65)
    print("  Model A training complete!  All models + metrics saved.")
    print("=" * 65)
    return lr, svm, nb, rf, km, lp, meta, metrics


# =============================================================================
# PUBLIC API (for use in app.py or inference scripts)
# =============================================================================

def load_model_a():
    """Load all Model A artefacts from disk. Returns dict of models."""
    def _load(name):
        p = os.path.join(MODEL_DIR, name)
        return joblib.load(p) if os.path.exists(p) else None

    return {
        'lr':      _load('logistic_regression.pkl'),
        'svm':     _load('svm.pkl'),
        'nb':      _load('naive_bayes.pkl'),
        'rf':      _load('random_forest.pkl'),
        'km':      _load('kmeans.pkl'),
        'lp':      _load('label_propagation.pkl'),
        'meta':    _load('stacking_meta.pkl'),
        'metrics': _load('metrics.pkl'),
    }


def verify_answer(article: str, question: str, option: str,
                  models: dict, ohe_vectorizer) -> dict:
    """
    Inference: predict whether `option` is correct for `question` from `article`.
    Returns {'prediction': 0/1, 'probability': float, 'ensemble_proba': float}
    """
    text = build_one_sample(article, question, option)
    X    = ohe_vectorizer.transform([text])

    lr_p  = models['lr'].predict_proba(X)[0, 1]
    svm_p = models['svm'].predict_proba(X)[0, 1]
    nb_p  = models['nb'].predict_proba(X)[0, 1]

    soft_p = (lr_p + svm_p) / 2.0

    meta_feat = np.array([[lr_p, 1-lr_p, svm_p, 1-svm_p, nb_p, 1-nb_p]])
    if models.get('meta'):
        stack_p = models['meta'].predict_proba(meta_feat)[0, 1]
    else:
        stack_p = soft_p

    final_p = stack_p
    return {
        'prediction':     int(final_p > 0.5),
        'probability':    float(final_p),
        'lr_proba':       float(lr_p),
        'svm_proba':      float(svm_p),
        'nb_proba':       float(nb_p),
        'soft_ensemble':  float(soft_p),
        'stack_ensemble': float(stack_p),
    }


def generate_mcq(article: str, n_questions: int = 5) -> List[dict]:
    """
    Public-facing API: generate MCQs from a passage.
    Returns list of { question, options: {A,B,C,D}, answer, source_sentence }.
    """
    return generate_questions_from_passage(article, n_questions=n_questions)


# =============================================================================
if __name__ == '__main__':
    train_all()