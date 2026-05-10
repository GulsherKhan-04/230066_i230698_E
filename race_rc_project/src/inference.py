"""
inference.py
Unified inference API — used by the Streamlit UI and the Colab notebook.

Public functions:
  run_inference(article, race_rows=None) → {'questions': [...], 'latency_ms': N}
  verify_answer(article, question, chosen_text, correct_text) → dict
  get_model_metrics() → dict
"""

import os
import sys
import pickle
import time
import random

import numpy as np
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import (
    clean_text, tokenize, split_into_sentences,
    cosine_similarity_feature, tfidf_cosine_similarity, build_one_sample,
    PROCESSED_DIR,
)
from model_a_train import (
    generate_questions_from_passage, rank_questions,
    extract_correct_answer, ensemble_predict_proba,
)
from model_b_train import generate_distractors, generate_hints

MODEL_A_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', 'models', 'model_a', 'traditional'
)
MODEL_B_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', 'models', 'model_b', 'traditional'
)


# ─────────────────────────────────────────────────────────────────────────────
# MODEL CACHE  (loaded once, reused for every call)
# ─────────────────────────────────────────────────────────────────────────────

_cache = {}


def load_models():
    """Load all trained models from disk on first call; return cache thereafter."""
    if _cache:
        return _cache

    def safe_load(path, label):
        if os.path.exists(path):
            return joblib.load(path)
        print(f"  WARNING: {label} not found at {path}.")
        return None

    _cache['lr']          = safe_load(os.path.join(MODEL_A_DIR, 'logistic_regression.pkl'), 'LR')
    _cache['svm']         = safe_load(os.path.join(MODEL_A_DIR, 'svm.pkl'),                 'SVM')
    _cache['nb']          = safe_load(os.path.join(MODEL_A_DIR, 'naive_bayes.pkl'),          'NB')
    _cache['kmeans']      = safe_load(os.path.join(MODEL_A_DIR, 'kmeans.pkl'),               'KMeans')
    _cache['dist_ranker'] = safe_load(os.path.join(MODEL_B_DIR, 'distractor_ranker.pkl'),    'DistRanker')
    _cache['hint_scorer'] = safe_load(os.path.join(MODEL_B_DIR, 'hint_scorer.pkl'),          'HintScorer')

    for pkl_key, fname in [('ohe', 'ohe_vectorizer.pkl'), ('tfidf', 'tfidf_vectorizer.pkl')]:
        path = os.path.join(PROCESSED_DIR, fname)
        if os.path.exists(path):
            with open(path, 'rb') as f:
                _cache[pkl_key] = pickle.load(f)
        else:
            print(f"  WARNING: {fname} not found. Run preprocessing.py first.")
            _cache[pkl_key] = None

    return _cache


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def remove_answer_from_question(question_text, answer_text):
    """
    Utility: replace answer tokens in question with '___'.
    Kept for tests and edge cases; NOT called in the main quiz flow.
    """
    import re
    for token in tokenize(answer_text):
        if len(token) > 3:
            pattern = r'\b' + re.escape(token) + r'\b'
            question_text = re.sub(pattern, '___', question_text, flags=re.IGNORECASE)
    return question_text


def shuffle_options(correct_answer, distractors):
    """
    Randomly assign correct answer + 3 distractors to slots A/B/C/D.
    Returns (options_dict, correct_label).
    """
    pool = [correct_answer] + distractors[:3]
    random.shuffle(pool)
    idx   = pool.index(correct_answer)
    lbls  = ['A', 'B', 'C', 'D']
    return {lbls[i]: pool[i] for i in range(4)}, lbls[idx]


def _get_hints(article, question, models):
    """Generate 3 graduated hints; use ML scorer when available."""
    if models.get('hint_scorer'):
        return generate_hints(
            article, question, models['hint_scorer'],
            tfidf_vec=models.get('tfidf'),
        )
    sents = split_into_sentences(article)
    return [f"Hint {i+1}: {s[:100]} …" for i, s in enumerate(sents[:3])]


def _build_fallback_distractors(article, correct_answer, n=3):
    """Rule-based fallback distractors when no trained ranker is available."""
    ans_set = set(tokenize(correct_answer))
    pool    = list(dict.fromkeys([
        t for t in tokenize(article) if t not in ans_set and len(t) > 3
    ]))
    while len(pool) < n:
        pool.append(f"option {len(pool) + 1}")
    return pool[:n]


# ─────────────────────────────────────────────────────────────────────────────
# QUESTION BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

def build_question_from_race_row(article, row, models):
    """
    Build a question dict directly from a RACE dataset row.
    All content (question text, options, correct answer) comes straight from
    the CSV — NO template generation, so questions are always grammatical.
    Only hints are ML-generated.
    """
    correct_letter = str(row.get('answer', 'A')).strip().upper()
    correct_answer = str(row.get(correct_letter, ''))
    hints          = _get_hints(article, str(row.get('question', '')), models)

    return {
        'question':        str(row.get('question', '')),
        'correct_answer':  correct_answer,
        'correct_label':   correct_letter,
        'options': {
            'A': str(row.get('A', '')),
            'B': str(row.get('B', '')),
            'C': str(row.get('C', '')),
            'D': str(row.get('D', '')),
        },
        'hints':           hints,
        'source_sentence': article[:200],
    }


def build_question_from_template(article, q_text, src_sent, models):
    """
    Build a question dict from a template-generated question string.
    Used as a fallback for custom (non-dataset) passages.

    The correct answer is extracted by TF-IDF cosine similarity:
    the article sentence most similar to the question → first 3 content words.
    """
    correct_answer = extract_correct_answer(article, q_text)

    if models.get('dist_ranker'):
        distractors = generate_distractors(
            article, correct_answer, models['dist_ranker'],
            tfidf_vec=models.get('tfidf'),
        )
    else:
        distractors = _build_fallback_distractors(article, correct_answer)

    options_dict, correct_label = shuffle_options(correct_answer, distractors)
    hints = _get_hints(article, q_text, models)

    return {
        'question':        q_text,
        'correct_answer':  correct_answer,
        'correct_label':   correct_label,
        'options':         options_dict,
        'hints':           hints,
        'source_sentence': src_sent,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

def run_inference(article, race_rows=None):
    """
    Generate a quiz of up to 5 questions for a reading passage.

    Parameters
    ----------
    article   : str   — the reading passage text
    race_rows : list  — optional list of RACE dataset row dicts.
                When provided, real human-written questions are used directly
                (no template generation for those slots).

    Returns
    -------
    dict:
      'questions'  : list of up to 5 question dicts with keys:
                     question, correct_answer, correct_label,
                     options (A/B/C/D), hints, source_sentence
      'latency_ms' : int
    """
    t0     = time.time()
    models = load_models()

    question_list = []

    # ── Use real RACE questions when provided ──────────────────────────────
    if race_rows:
        for row in race_rows[:5]:
            question_list.append(build_question_from_race_row(article, row, models))

    # ── Fill remaining slots with template-based questions ─────────────────
    n_needed = 5 - len(question_list)
    if n_needed > 0:
        candidates = generate_questions_from_passage(article, n_questions=n_needed + 3)
        ranked     = rank_questions(candidates, article)
        for q_text, src_sent in ranked[:n_needed]:
            question_list.append(
                build_question_from_template(article, q_text, src_sent, models)
            )

    latency_ms = int((time.time() - t0) * 1000)
    print(f"  run_inference: {len(question_list)} questions in {latency_ms} ms")

    return {'questions': question_list, 'latency_ms': latency_ms}


# ─────────────────────────────────────────────────────────────────────────────
# ANSWER VERIFICATION
# ─────────────────────────────────────────────────────────────────────────────

def verify_answer(article, question, chosen_option_text, correct_answer_text):
    """
    Verify whether the chosen option is correct.

    Ground truth  : direct text match (clean_text comparison)
    Confidence    : TF-IDF cosine similarity between article and chosen option,
                    or ensemble LR+SVM probability when models are trained.

    Returns: {is_correct, confidence, method}
    """
    models     = load_models()
    is_correct = clean_text(chosen_option_text) == clean_text(correct_answer_text)

    # Try ML ensemble confidence first
    if models.get('lr') and models.get('svm') and models.get('ohe'):
        try:
            text  = build_one_sample(article, question, chosen_option_text)
            X_vec = models['ohe'].transform([text])
            proba = ensemble_predict_proba(models['lr'], models['svm'], X_vec)
            conf  = float(proba[0][1])
            return {
                'is_correct': is_correct,
                'confidence': conf if is_correct else (1.0 - conf),
                'method': 'ensemble + direct match',
            }
        except Exception:
            pass

    # Fallback: TF-IDF cosine similarity as confidence signal
    if models.get('tfidf'):
        try:
            cos_chosen  = tfidf_cosine_similarity(article, chosen_option_text,   models['tfidf'])
            cos_correct = tfidf_cosine_similarity(article, correct_answer_text,  models['tfidf'])
            conf = cos_chosen / (cos_chosen + cos_correct + 1e-9)
            return {
                'is_correct': is_correct,
                'confidence': conf if is_correct else (1.0 - conf),
                'method': 'tfidf cosine similarity',
            }
        except Exception:
            pass

    return {
        'is_correct': is_correct,
        'confidence': 1.0 if is_correct else 0.0,
        'method': 'direct match',
    }


# ─────────────────────────────────────────────────────────────────────────────
# METRICS FOR DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────

def get_model_metrics():
    """Return saved evaluation metrics for the analytics dashboard."""
    metrics  = {}
    ma_path  = os.path.join(MODEL_A_DIR, 'metrics.pkl')
    mb_path  = os.path.join(MODEL_B_DIR, 'metrics.pkl')
    if os.path.exists(ma_path):
        metrics['model_a'] = joblib.load(ma_path)
    if os.path.exists(mb_path):
        metrics['model_b'] = joblib.load(mb_path)
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    sample = (
        "The Amazon rainforest is often referred to as the lungs of the Earth. "
        "It produces 20 percent of the world's oxygen and is home to more than "
        "10 million species of plants, animals, and insects. The rainforest covers "
        "5.5 million square kilometres across nine countries. Deforestation is one "
        "of the biggest threats to this vital ecosystem. Scientists are urging "
        "governments and companies to take immediate action to protect the forest."
    )
    result = run_inference(sample)
    for i, q in enumerate(result['questions'], 1):
        print(f"\n--- Question {i}/5 ---")
        print(f"Q : {q['question']}")
        for k, v in q['options'].items():
            marker = " ← correct" if k == q['correct_label'] else ""
            print(f"  {k}: {v}{marker}")
    print(f"\nLatency: {result['latency_ms']} ms")
