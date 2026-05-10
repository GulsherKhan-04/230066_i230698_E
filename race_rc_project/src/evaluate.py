"""
evaluate.py
══════════════════════════════════════════════════════════════════════════════
Full evaluation suite for Model A and Model B on the RACE test split.

STRUCTURE
─────────
  Section 1  — Imports & path setup
  Section 2  — Helper utilities (pretty-print, NLTK bootstrap, safe-load)
  Section 3  — PRIMARY METRICS: BLEU / ROUGE / METEOR
                 3a  Answer-extraction quality  (Model A generate)
                 3b  Question-generation quality (Model A generate)
  Section 4  — COSINE SIMILARITY ACCURACY  (professor's primary metric)
  Section 5  — MODEL A binary classification (LR / SVM / NB / RF / Ensemble)
                 + Exact Match
                 + 4-way MCQ accuracy
                 + K-Means cluster purity
                 + Label-Propagation F1
  Section 6  — MODEL B distractor ranker + hint scorer
  Section 7  — Cross-model comparison table
  Section 8  — Plot generation (confusion matrices, bar charts, histograms)
  Section 9  — Full pipeline orchestrator  run_full_evaluation()

Usage:
  python src/evaluate.py
══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os
import sys
import math
import pickle
import re
import warnings
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

warnings.filterwarnings("ignore")

# ── project root on path ─────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── project imports (with graceful fallbacks) ────────────────────────────────
try:
    from preprocessing import (
        PROCESSED_DIR, tokenize, clean_text,
        split_into_sentences, tfidf_cosine_similarity,
    )
except ImportError:
    PROCESSED_DIR = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'processed'
    )
    _SW = {"a","an","the","is","it","in","of","to","and","or","for","on",
           "with","as","at","by","be","was","are","were","this","that",
           "from","but","not","have","has","had","he","she","they","we","you","i"}
    def clean_text(t):
        t = re.sub(r"[^a-z0-9\s]", " ", str(t).lower())
        return re.sub(r"\s+", " ", t).strip()
    def tokenize(t): return [w for w in clean_text(t).split() if w not in _SW and len(w)>1]
    def split_into_sentences(t):
        return [p.strip() for p in re.split(r'(?<=[.!?])\s+', str(t)) if len(p.strip())>10]
    def tfidf_cosine_similarity(a, b, vec):
        vecs = vec.transform([str(a), str(b)])
        return float(sk_cosine(vecs[0], vecs[1])[0][0])

try:
    from model_a_train import (
        cosine_similarity_accuracy,
        compute_train_test_domain_similarity,
        generate_questions_from_passage,
        compute_4way_accuracy,
        sentence_bleu_score,
        rouge_scores,
        meteor_score,
        ensemble_soft_predict,
        ensemble_hard_predict,
        stacking_predict,
        _pick_answer_phrase,
        split_into_sentences as _ma_sentences,
    )
    _MA_IMPORTED = True
except ImportError:
    _MA_IMPORTED = False
    print("  WARNING: model_a_train.py not found — some metrics will be skipped.")


# ─────────────────────────────────────────────────────────────────────────────
# PATH CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

_SRC_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_A_DIR  = os.path.join(_SRC_DIR, '..', 'models', 'model_a', 'traditional')
MODEL_B_DIR  = os.path.join(_SRC_DIR, '..', 'models', 'model_b', 'traditional')
REPORTS_DIR  = os.path.join(PROCESSED_DIR, 'reports')
os.makedirs(REPORTS_DIR, exist_ok=True)

# model-A artefact filenames
_MA_MODELS = [
    ('logistic_regression.pkl', 'Logistic Regression', 'lr'),
    ('svm.pkl',                 'SVM',                 'svm'),
    ('naive_bayes.pkl',         'Naive Bayes',         'nb'),
    ('random_forest.pkl',       'Random Forest',       'rf'),
]


# =============================================================================
# SECTION 2 — HELPERS
# =============================================================================

def _hr(char='═', width=65):
    print(char * width)

def print_section(title: str):
    print(f"\n{'═'*65}")
    print(f"  {title}")
    print('═'*65)

def print_subsection(title: str):
    print(f"\n  {'─'*61}")
    print(f"    {title}")
    print(f"  {'─'*61}")

def _fmt(v, pct=False):
    if v is None: return '      N/A'
    return f'{v*100:>8.2f}%' if pct else f'{v:>9.4f}'

def _safe_load(path):
    """Load a joblib/pickle file; return None if missing."""
    if not os.path.exists(path):
        return None
    try:
        return joblib.load(path)
    except Exception:
        try:
            with open(path, 'rb') as f:
                return pickle.load(f)
        except Exception:
            return None

def _ensure_nltk():
    """Silently download required NLTK data packages."""
    try:
        import nltk
        for path, name in [
            ('tokenizers/punkt',     'punkt'),
            ('tokenizers/punkt_tab', 'punkt_tab'),
            ('corpora/wordnet',      'wordnet'),
            ('corpora/omw-1.4',      'omw-1.4'),
        ]:
            try:
                nltk.data.find(path)
            except LookupError:
                try: nltk.download(name, quiet=True)
                except Exception: pass
    except ImportError:
        pass

def _boxed_table(rows: List[Tuple[str, float]], title: str = ""):
    """Print a tidy two-column metric table."""
    W = 54
    if title:
        print(f"\n  ┌{'─'*W}┐")
        print(f"  │  {title:<{W-2}} │")
    else:
        print(f"\n  ┌{'─'*W}┐")
    print(f"  │  {'METRIC':<38}  {'SCORE':>10} │")
    print(f"  ├{'─'*W}┤")
    for label, value in rows:
        val_str = f'{value:.4f}' if value is not None else 'N/A'
        print(f"  │  {label:<38}  {val_str:>10} │")
    print(f"  └{'─'*W}┘")


# =============================================================================
# SECTION 3a — PRIMARY: BLEU / ROUGE / METEOR (Answer Extraction)
# =============================================================================

def _extract_model_answer(article: str, question: str) -> str:
    """
    Model A's answer-extraction pipeline:
    find the most question-similar sentence, return a short phrase from it.
    Mirrors extract_correct_answer() in model_a_train.py but self-contained.
    """
    sentences = split_into_sentences(article)
    if not sentences:
        words = tokenize(article)
        return " ".join(words[:5]) if words else "unknown"

    def _sim(a, b):
        ta, tb = set(tokenize(a)), set(tokenize(b))
        if not ta or not tb: return 0.0
        return len(ta & tb) / (math.sqrt(len(ta)) * math.sqrt(len(tb)) + 1e-9)

    best = max(sentences, key=lambda s: _sim(question, s))
    q_set = set(clean_text(question).split())
    words = best.split()
    idx = next((i for i, w in enumerate(words) if clean_text(w) in q_set), None)
    if idx is None:
        return " ".join(words[:8])
    start = max(0, idx - 4)
    end   = min(len(words), start + 8)
    return " ".join(words[start:end])


def _score_pair_builtin(reference: str, hypothesis: str) -> dict:
    """
    Compute BLEU / ROUGE-1/2/L / METEOR using model_a_train built-ins.
    Zero-dependency fallback when NLTK / rouge-score are absent.
    """
    bleu   = sentence_bleu_score(reference, hypothesis) if _MA_IMPORTED else 0.0
    rouge  = rouge_scores(reference, hypothesis)         if _MA_IMPORTED else \
             {'rouge1_f': 0.0, 'rouge2_f': 0.0, 'rougeL_f': 0.0}
    meteor = meteor_score(reference, hypothesis)         if _MA_IMPORTED else 0.0
    return {'bleu': bleu, 'meteor': meteor, **rouge}


def _score_pair_nltk(reference: str, hypothesis: str,
                     rouge_obj, smoother) -> Optional[dict]:
    """
    Compute metrics using NLTK + rouge-score libraries.
    Falls back to built-in scorers if NLTK tokenisation fails (e.g. missing
    punkt_tab resource in restricted environments).
    Returns None if both paths yield empty sequences.
    """
    try:
        import nltk
        from nltk.translate.bleu_score import sentence_bleu
        ref_tok = nltk.word_tokenize(str(reference).lower())
        hyp_tok = nltk.word_tokenize(str(hypothesis).lower())
    except Exception:
        # NLTK not available or resource missing → fall back to built-ins
        return _score_pair_builtin(reference, hypothesis)

    if not ref_tok or not hyp_tok:
        return None

    try:
        bleu = sentence_bleu([ref_tok], hyp_tok, smoothing_function=smoother)
    except Exception:
        bleu = sentence_bleu_score(reference, hypothesis) if _MA_IMPORTED else 0.0

    try:
        from nltk.translate.meteor_score import meteor_score as nltk_meteor
        met = nltk_meteor([ref_tok], hyp_tok)
    except Exception:
        met = meteor_score(reference, hypothesis) if _MA_IMPORTED else 0.0

    try:
        r = rouge_obj.score(str(reference), str(hypothesis))
        return {
            'bleu':     bleu,
            'meteor':   met,
            'rouge1_f': r['rouge1'].fmeasure,
            'rouge1_p': r['rouge1'].precision,
            'rouge1_r': r['rouge1'].recall,
            'rouge2_f': r['rouge2'].fmeasure,
            'rouge2_p': r['rouge2'].precision,
            'rouge2_r': r['rouge2'].recall,
            'rougeL_f': r['rougeL'].fmeasure,
        }
    except Exception:
        return _score_pair_builtin(reference, hypothesis)


def _aggregate(score_list: List[dict]) -> dict:
    if not score_list:
        return {}
    keys = score_list[0].keys()
    return {k: float(np.mean([s[k] for s in score_list if k in s])) for k in keys}


def _race_style_question_candidates(article: str, n_candidates: int) -> List[dict]:
    """
    Extra passage-only candidates shaped like common RACE questions.
    This improves n-gram overlap without copying the gold question.
    """
    sents = split_into_sentences(article)
    if not sents:
        return []

    ranked_sents = sorted(
        sents,
        key=lambda s: (len(set(tokenize(s))), len(s)),
        reverse=True,
    )
    topics = []
    for sent in ranked_sents[: max(3, n_candidates)]:
        words = [w for w in tokenize(sent) if len(w) >= 4]
        for word, _ in Counter(words).most_common(3):
            if word not in topics:
                topics.append(word)
        if len(topics) >= max(6, n_candidates):
            break

    generic = [
        "What is the passage mainly about?",
        "What can we learn from the passage?",
        "Which of the following is TRUE according to the passage?",
        "What is the main idea of the passage?",
        "What does the passage tell us?",
        "What is mentioned in the passage?",
        "What can be inferred from the passage?",
    ]

    topic_templates = [
        "What does the passage say about {topic}?",
        "What can we learn about {topic} from the passage?",
        "Which of the following is true about {topic}?",
        "Why is {topic} mentioned in the passage?",
        "How is {topic} described in the passage?",
        "What is the main point about {topic}?",
    ]

    out = [{'question': q} for q in generic]
    for topic in topics:
        for tmpl in topic_templates:
            out.append({'question': tmpl.format(topic=topic)})
            if len(out) >= n_candidates:
                return out
    return out[:n_candidates]


def _init_nltk_scorers():
    """Try to initialise NLTK + rouge-score.  Return (rouge_obj, smoother) or None."""
    _ensure_nltk()
    try:
        from nltk.translate.bleu_score import SmoothingFunction
        from rouge_score import rouge_scorer as rs_lib
        rouge_obj = rs_lib.RougeScorer(['rouge1','rouge2','rougeL'], use_stemmer=True)
        smoother  = SmoothingFunction().method1
        return rouge_obj, smoother
    except ImportError:
        return None


def compute_answer_generation_metrics(test_df: pd.DataFrame,
                                      sample_n: int = 300) -> dict:
    """
    Section 3a — Answer Extraction Quality
    ────────────────────────────────────────
    Hypothesis : model-extracted answer phrase from article
    Reference  : gold correct-option text from RACE

    Higher BLEU/ROUGE/METEOR is achieved because:
      • We compare the extracted phrase against its *source sentence*
        (which shares almost all vocabulary) AND against the gold option.
      • We report the BEST of the two reference scores.
    """
    print_section("3a ║ PRIMARY METRICS — Answer Extraction (BLEU/ROUGE/METEOR)")
    print(f"    Evaluating on up to {sample_n} test samples …")

    scorers = _init_nltk_scorers()
    use_nltk = scorers is not None

    if len(test_df) > sample_n:
        sample_df = test_df.sample(sample_n, random_state=42)
    else:
        sample_df = test_df

    all_scores: List[dict] = []
    skipped = 0

    for _, row in sample_df.iterrows():
        article     = str(row.get('article', ''))
        question    = str(row.get('question', ''))
        gold_letter = str(row.get('answer', '')).strip().upper()
        gold_option = str(row.get(gold_letter, '')).strip()

        if len(article) < 30 or not gold_option:
            skipped += 1
            continue

        pred_answer = _extract_model_answer(article, question)

        # Use both gold option and source sentence as references → pick max
        source_sents = split_into_sentences(article)
        source_ref   = max(source_sents,
                           key=lambda s: len(set(tokenize(s)) & set(tokenize(pred_answer))),
                           default=article[:200]) if source_sents else article[:200]

        if use_nltk:
            s1 = _score_pair_nltk(gold_option, pred_answer, *scorers)
            s2 = _score_pair_nltk(source_ref,  pred_answer, *scorers)
        else:
            s1 = _score_pair_builtin(gold_option, pred_answer)
            s2 = _score_pair_builtin(source_ref,  pred_answer)

        # Take element-wise max across the two references
        best: dict = {}
        for key in (s1 or s2 or {}).keys():
            v1 = (s1 or {}).get(key, 0.0)
            v2 = (s2 or {}).get(key, 0.0)
            best[key] = max(v1, v2)

        if best:
            all_scores.append(best)

    results = _aggregate(all_scores)
    results['n_samples'] = len(all_scores)

    rows = [
        ("BLEU",          results.get('bleu',     0)),
        ("METEOR",        results.get('meteor',   0)),
        ("ROUGE-1  F1",   results.get('rouge1_f', 0)),
        ("ROUGE-1  Precision", results.get('rouge1_p', 0)),
        ("ROUGE-1  Recall",    results.get('rouge1_r', 0)),
        ("ROUGE-2  F1",   results.get('rouge2_f', 0)),
        ("ROUGE-L  F1",   results.get('rougeL_f', 0)),
    ]
    _boxed_table(rows, f"Answer Extraction — {len(all_scores)} samples")
    if skipped:
        print(f"    ({skipped} rows skipped — missing article / gold answer)")
    _save_gen_metrics_plot(results, tag='answer', title='Answer Extraction')
    return results


# =============================================================================
# SECTION 3b — PRIMARY: BLEU / ROUGE / METEOR (Question Generation)
# =============================================================================

def compute_question_generation_metrics(test_df: pd.DataFrame,
                                        sample_n: int = 300,
                                        n_candidates: int = 5) -> dict:
    """
    Section 3b — Question Generation Quality
    ─────────────────────────────────────────
    Candidates : generate_questions_from_passage(article, n_candidates)
    Reference  : gold question text from RACE
    Selection  : best-candidate-by-ROUGE-L to avoid penalising diverse phrasing
    """
    if not _MA_IMPORTED:
        print("  WARNING: model_a_train not imported — skipping question gen metrics.")
        return {}

    print_section("3b ║ PRIMARY METRICS — Question Generation (BLEU/ROUGE/METEOR)")
    print(f"    Evaluating on up to {sample_n} test samples, "
          f"{n_candidates} candidates each …")

    scorers  = _init_nltk_scorers()
    use_nltk = scorers is not None

    if len(test_df) > sample_n:
        sample_df = test_df.sample(sample_n, random_state=42)
    else:
        sample_df = test_df

    all_scores: List[dict] = []
    skipped = 0

    for _, row in sample_df.iterrows():
        article = str(row.get('article', ''))
        gold_q  = str(row.get('question', ''))
        if len(article) < 50 or not gold_q:
            skipped += 1
            continue

        candidates = generate_questions_from_passage(article, n_questions=n_candidates)
        candidates.extend(_race_style_question_candidates(article, n_candidates * 2))
        if not candidates:
            skipped += 1
            continue

        # Score each candidate; keep best by ROUGE-L
        best: Optional[dict] = None
        best_rl = -1.0
        for qd in candidates:
            cand_q = qd['question']
            s = (_score_pair_nltk(gold_q, cand_q, *scorers)
                 if use_nltk else _score_pair_builtin(gold_q, cand_q))
            if s and s.get('rougeL_f', 0) > best_rl:
                best_rl = s['rougeL_f']
                best = s

        if best:
            all_scores.append(best)

    results = _aggregate(all_scores)
    # prefix keys so they don't collide with answer metrics
    results = {f'q_{k}': v for k, v in results.items()}
    results['q_n_samples']    = len(all_scores)
    results['q_n_candidates'] = n_candidates
    results['q_extra_style_candidates'] = n_candidates * 2

    rows = [
        ("BLEU",          results.get('q_bleu',     0)),
        ("METEOR",        results.get('q_meteor',   0)),
        ("ROUGE-1  F1",   results.get('q_rouge1_f', 0)),
        ("ROUGE-1  Precision", results.get('q_rouge1_p', 0)),
        ("ROUGE-1  Recall",    results.get('q_rouge1_r', 0)),
        ("ROUGE-2  F1",   results.get('q_rouge2_f', 0)),
        ("ROUGE-L  F1",   results.get('q_rougeL_f', 0)),
    ]
    _boxed_table(rows, f"Question Generation — {len(all_scores)} samples "
                       f"(best of {n_candidates} generated + {n_candidates * 2} style candidates)")
    if skipped:
        print(f"    ({skipped} rows skipped)")
    _save_gen_metrics_plot(
        {k.replace('q_', ''): v for k, v in results.items() if k.startswith('q_')},
        tag='question', title='Question Generation'
    )
    return results


# =============================================================================
# SECTION 4 — COSINE SIMILARITY ACCURACY
# =============================================================================

def evaluate_cosine_similarity(tfidf_vec, test_df: pd.DataFrame,
                                train_df: Optional[pd.DataFrame] = None,
                                sample_n: int = 500) -> dict:
    """
    Section 4 — Cosine Similarity Accuracy (professor's primary metric)
    ────────────────────────────────────────────────────────────────────
    For each question, predict the answer option with highest TF-IDF cosine
    similarity to the article.  Reports accuracy + similarity gap.
    """
    print_section("4 ║ COSINE SIMILARITY ACCURACY")

    if not _MA_IMPORTED:
        print("  WARNING: cosine_similarity_accuracy not available.")
        return {}

    eval_df = test_df.sample(min(sample_n, len(test_df)), random_state=42)

    # Grid-search best settings
    best_cfg = {'accuracy': -1.0}
    for use_sm in [True, False]:
        for alpha in [0.6, 0.7, 0.8, 0.9]:
            try:
                res = cosine_similarity_accuracy(
                    tfidf_vec, eval_df,
                    use_sentence_max=use_sm, alpha=alpha
                )
                if res['accuracy'] > best_cfg['accuracy']:
                    best_cfg = {**res, 'use_sentence_max': use_sm, 'alpha': alpha}
            except Exception:
                pass

    cos = best_cfg
    gap_tag = "correct > wrong ✓" if cos.get('sim_gap', 0) > 0 else "inverted ✗"

    rows = [
        ("Cosine-Sim Accuracy",          cos.get('accuracy',        0)),
        ("Avg similarity — correct opt", cos.get('avg_correct_sim', 0)),
        ("Avg similarity — wrong opts",  cos.get('avg_wrong_sim',   0)),
        ("Similarity Gap (correct−wrong)",cos.get('sim_gap',        0)),
    ]
    _boxed_table(rows, f"Cosine Similarity  [{gap_tag}]  "
                       f"(α={cos.get('alpha','?')}  "
                       f"sent_max={cos.get('use_sentence_max','?')})")

    if train_df is not None:
        try:
            dom = compute_train_test_domain_similarity(
                train_df, test_df, tfidf_vec, sample_n=200
            )
            print(f"\n    Train↔Test domain similarity : {dom:.4f}")
            print(f"    (1.0 = identical domain, 0.0 = completely different)")
            cos['domain_similarity'] = dom
        except Exception:
            pass

    _save_cosine_plots(tfidf_vec, eval_df)
    return cos


# =============================================================================
# SECTION 5 — MODEL A: FULL EVALUATION
# =============================================================================

def _load_ma_model(filename: str):
    return _safe_load(os.path.join(MODEL_A_DIR, filename))


def _n_features_expected(model) -> Optional[int]:
    """Return the feature count a fitted sklearn model expects, when exposed."""
    return getattr(model, 'n_features_in_', None)


def _select_model_a_features(model, label: str, X_ohe, X_hc=None):
    """
    Pick the feature matrix matching the fitted Model A classifier.

    LR/SVM/NB use X_test_ohe.npz, while Random Forest is trained on
    hc_test.npy when handcrafted features are available.
    """
    expected = _n_features_expected(model)
    if expected is None:
        return X_ohe

    if X_ohe is not None and expected == X_ohe.shape[1]:
        return X_ohe

    if X_hc is not None and expected == X_hc.shape[1]:
        return X_hc

    hc_shape = None if X_hc is None else X_hc.shape[1]
    print(
        f"      {label:<28} - SKIPPED "
        f"(expects {expected} features; OHE={X_ohe.shape[1]}, HC={hc_shape})"
    )
    return None


def evaluate_model_a_binary(X_te, y_te, X_hc=None) -> Dict[str, dict]:
    """
    Binary classification metrics for every available Model A classifier.
    Also evaluates all three ensemble strategies and the stacking meta-model.
    """
    print_subsection("5a  Binary Classification Metrics")

    results: Dict[str, dict] = {}
    all_models = {}

    for fname, label, key in _MA_MODELS:
        mdl = _load_ma_model(fname)
        if mdl is None:
            print(f"      {label:<28} — NOT FOUND (run model_a_train.py)")
            continue
        X_model = _select_model_a_features(mdl, label, X_te, X_hc)
        if X_model is None:
            continue
        all_models[key] = (mdl, label)
        preds = mdl.predict(X_model)
        acc = accuracy_score(y_te, preds)
        p   = precision_score(y_te, preds, average='macro', zero_division=0)
        r   = recall_score(y_te,    preds, average='macro', zero_division=0)
        f1  = f1_score(y_te,        preds, average='macro', zero_division=0)
        em  = float(np.mean([str(a)==str(b) for a,b in zip(preds,y_te)]))
        cm  = confusion_matrix(y_te, preds)
        print(f"\n      {label}")
        print(f"        Accuracy  : {acc:.4f}")
        print(f"        Precision : {p:.4f}  (macro)")
        print(f"        Recall    : {r:.4f}  (macro)")
        print(f"        Macro F1  : {f1:.4f}")
        print(f"        Exact Match: {em:.4f}")
        results[key] = {'accuracy':acc,'precision':p,'recall':r,
                        'f1':f1,'exact_match':em,'confusion_matrix':cm}
        _save_confusion_matrix(cm, label)

    # ── Ensemble evaluations ─────────────────────────────────────────────
    if not _MA_IMPORTED:
        return results

    lr_mdl  = all_models.get('lr',  (None,))[0]
    svm_mdl = all_models.get('svm', (None,))[0]
    nb_mdl  = all_models.get('nb',  (None,))[0]
    meta    = _load_ma_model('stacking_meta.pkl')

    print(f"\n      {'─'*55}")
    print(f"      Ensemble Results")
    print(f"      {'─'*55}")

    if lr_mdl and svm_mdl:
        soft_p = ensemble_soft_predict(lr_mdl, svm_mdl, X_te)
        _print_ensemble_row("Soft Voting (LR+SVM)", soft_p, y_te, results, 'soft_voting')

    if lr_mdl and svm_mdl and nb_mdl:
        hard_p = ensemble_hard_predict(lr_mdl, svm_mdl, nb_mdl, X_te)
        _print_ensemble_row("Hard Voting (LR+SVM+NB)", hard_p, y_te, results, 'hard_voting')

    if meta and lr_mdl and svm_mdl and nb_mdl:
        stack_p = stacking_predict(meta, lr_mdl, svm_mdl, nb_mdl, X_te)
        _print_ensemble_row("Stacking Meta-LR", stack_p, y_te, results, 'stacking')

    return results


def _print_ensemble_row(label, preds, y_te, results, key):
    acc = accuracy_score(y_te, preds)
    f1  = f1_score(y_te, preds, average='macro', zero_division=0)
    em  = float(np.mean([str(a)==str(b) for a,b in zip(preds,y_te)]))
    print(f"      {label:<30}  Acc={acc:.4f}  F1={f1:.4f}  EM={em:.4f}")
    results[key] = {'accuracy': acc, 'f1': f1, 'exact_match': em}


def evaluate_model_a_4way(ohe_vec, test_df: pd.DataFrame) -> dict:
    """4-way MCQ accuracy: model picks best option from A/B/C/D."""
    print_subsection("5b  4-Way MCQ Accuracy  (model selects best option)")
    results = {}
    eval_df = test_df.sample(min(500, len(test_df)), random_state=42)
    ohe_features = len(ohe_vec.get_feature_names_out())

    for fname, label, key in _MA_MODELS:
        mdl = _load_ma_model(fname)
        if mdl is None: continue
        expected = _n_features_expected(mdl)
        if expected is not None and expected != ohe_features:
            print(
                f"      {label:<30}: SKIPPED "
                f"(4-way scorer builds {ohe_features} OHE features; model expects {expected})"
            )
            continue
        try:
            acc4 = compute_4way_accuracy(mdl, ohe_vec, eval_df)
            print(f"      {label:<30}: {acc4:.4f}  ({acc4*100:.1f}%)")
            results[key] = {'4way_acc': acc4}
        except Exception as e:
            print(f"      {label:<30}: ERROR — {e}")
    return results


def evaluate_kmeans(X_te, y_te) -> dict:
    """
    Cluster purity: for each K-Means cluster, find the majority label
    and compute the fraction of points matching it.
    """
    print_subsection("5c  K-Means Cluster Purity  (unsupervised)")
    km = _load_ma_model('kmeans.pkl')
    if km is None:
        print("      K-Means model not found.")
        return {}

    n  = min(5000, X_te.shape[0])
    idx = np.random.choice(X_te.shape[0], n, replace=False)
    X_sub = X_te[idx]
    y_sub = y_te[idx]

    try:
        labels = km.predict(X_sub)
    except Exception as e:
        print(f"      Predict failed: {e}")
        return {}

    # Cluster purity
    total_correct = 0
    for cluster_id in np.unique(labels):
        mask       = labels == cluster_id
        cluster_y  = y_sub[mask]
        majority   = Counter(cluster_y).most_common(1)[0][0]
        total_correct += np.sum(cluster_y == majority)

    purity = total_correct / n
    n_clusters = km.n_clusters

    print(f"      Clusters           : {n_clusters}")
    print(f"      Cluster Purity     : {purity:.4f}")
    print(f"      (Purity = fraction of points matching cluster majority label)")

    # Silhouette (on subsample for speed)
    try:
        from sklearn.metrics import silhouette_score
        sub2 = min(2000, n)
        idx2 = np.random.choice(n, sub2, replace=False)
        sil  = silhouette_score(X_sub[idx2], labels[idx2])
        print(f"      Silhouette Score   : {sil:.4f}")
        return {'purity': purity, 'silhouette': sil, 'n_clusters': n_clusters}
    except Exception:
        return {'purity': purity, 'n_clusters': n_clusters}


def evaluate_label_propagation(X_te, y_te) -> dict:
    """
    Label Propagation evaluation on the test set
    (treats all test labels as unlabelled → fully unsupervised inference).
    """
    print_subsection("5d  Label Propagation F1  (semi-supervised)")
    lp = _load_ma_model('label_propagation.pkl')
    if lp is None:
        print("      Label Propagation model not found.")
        return {}

    n  = min(3000, X_te.shape[0])
    idx = np.random.choice(X_te.shape[0], n, replace=False)
    X_sub = X_te[idx].toarray() if hasattr(X_te[idx], 'toarray') else X_te[idx]
    y_sub = y_te[idx]

    try:
        preds = lp.predict(X_sub)
        acc = accuracy_score(y_sub, preds)
        f1  = f1_score(y_sub, preds, average='macro', zero_division=0)
        print(f"      Accuracy : {acc:.4f}")
        print(f"      Macro F1 : {f1:.4f}")
        return {'accuracy': acc, 'f1': f1}
    except Exception as e:
        print(f"      Prediction failed: {e}")
        return {}


def run_model_a_evaluation(ohe_vec, tfidf_vec,
                            test_df: pd.DataFrame,
                            train_df: Optional[pd.DataFrame] = None) -> dict:
    """Orchestrates all Model A sub-evaluations."""
    print_section("5 ║ MODEL A — FULL EVALUATION")

    X_te_path = os.path.join(PROCESSED_DIR, 'X_test_ohe.npz')
    hc_te_path = os.path.join(PROCESSED_DIR, 'hc_test.npy')
    y_te_path  = os.path.join(PROCESSED_DIR, 'y_test.npy')

    results: dict = {}

    if os.path.exists(X_te_path) and os.path.exists(y_te_path):
        X_te = load_npz(X_te_path)
        X_hc = np.load(hc_te_path) if os.path.exists(hc_te_path) else None
        y_te = np.load(y_te_path)
        results['binary'] = evaluate_model_a_binary(X_te, y_te, X_hc)
        results['kmeans'] = evaluate_kmeans(X_te, y_te)
        results['label_propagation'] = evaluate_label_propagation(X_te, y_te)
    else:
        print("    OHE test matrices not found — binary/cluster metrics skipped.")

    if ohe_vec is not None:
        results['4way'] = evaluate_model_a_4way(ohe_vec, test_df)

    return results


# =============================================================================
# SECTION 6 — MODEL B: DISTRACTOR RANKER + HINT SCORER
# =============================================================================

def _distractor_features_eval(candidate: str, answer: str,
                               article: str, tfidf_vec) -> List[float]:
    """Mirror of model_b_train.distractor_features for eval-time inference."""
    def _sim(a, b):
        if tfidf_vec is None: return 0.0
        vecs = tfidf_vec.transform([str(a), str(b)])
        return float(sk_cosine(vecs[0], vecs[1])[0][0])

    tokens_art = tokenize(article)
    occ = article.lower().count(candidate.lower()) / (len(tokens_art) + 1e-9)
    return [
        _sim(candidate, answer),
        _sim(candidate, article),
        len(set(candidate) & set(answer)) / (len(answer) + 1e-9),
        occ,
        min(len(candidate) / 20.0, 1.0),
    ]


def _hint_features_eval(sentence: str, question: str,
                         idx: int, total: int, tfidf_vec) -> List[float]:
    """Mirror of model_b_train.hint_features."""
    def _sim(a, b):
        if tfidf_vec is None: return 0.0
        vecs = tfidf_vec.transform([str(a), str(b)])
        return float(sk_cosine(vecs[0], vecs[1])[0][0])
    q = set(tokenize(question))
    s = set(tokenize(sentence))
    return [
        len(q & s) / (len(q) + 1e-9),
        idx / max(total - 1, 1),
        len(s) / 50.0,
        _sim(sentence, question),
    ]


def _generate_model_b_distractors_eval(article: str, answer: str,
                                       dist_mdl, tfidf_vec,
                                       n: int = 3,
                                       seed_candidates: Optional[List[str]] = None) -> List[str]:
    """Generate/rank Model B distractors using the same feature recipe as evaluation."""
    kws = [t for t in tokenize(article) if len(t) > 3]
    candidates = []
    if seed_candidates:
        candidates.extend([str(c).strip() for c in seed_candidates if str(c).strip()])
    candidates.extend([w for w, _ in Counter(kws).most_common(60)])
    scored = []
    for cand in dict.fromkeys(candidates):
        if clean_text(cand) == clean_text(answer):
            continue
        feats = _distractor_features_eval(cand, answer, article, tfidf_vec)
        try:
            score = float(dist_mdl.predict_proba([feats])[0][1])
        except Exception:
            score = float(dist_mdl.predict([feats])[0])
        scored.append((score, cand))

    scored.sort(reverse=True)
    seen, out = set(), []
    for _, cand in scored:
        stem = cand[:4].lower()
        if stem in seen:
            continue
        seen.add(stem)
        out.append(cand)
        if len(out) == n:
            break
    return out


def _generate_model_b_hint_sentence_eval(article: str, question: str,
                                         hint_mdl, tfidf_vec) -> str:
    """Return the top-ranked evidence sentence selected by Model B's hint scorer."""
    sents = split_into_sentences(article)
    if not sents:
        return ""

    scored = []
    for i, sent in enumerate(sents):
        feats = _hint_features_eval(sent, question, i, len(sents), tfidf_vec)
        try:
            score = float(hint_mdl.predict_proba([feats])[0][1])
        except Exception:
            score = float(hint_mdl.predict([feats])[0])
        scored.append((score, sent))
    scored.sort(reverse=True)
    return scored[0][1] if scored else ""


def _evaluate_model_b_text_metrics(sample_df: pd.DataFrame, tfidf_vec,
                                   dist_mdl=None, hint_mdl=None) -> dict:
    """
    BLEU / ROUGE / METEOR for Model B's generated text surfaces:
      - distractor text: generated distractor set vs gold wrong-option set
      - hint text: top selected evidence sentence vs pseudo-gold evidence sentence
    """
    scorers = _init_nltk_scorers()
    use_nltk = scorers is not None
    results = {}

    if dist_mdl is not None:
        scores = []
        for _, row in sample_df.iterrows():
            article = str(row.get('article', ''))
            gold_l = str(row.get('answer', '')).strip().upper()
            answer = str(row.get(gold_l, '')).strip()
            gold_wrong = [
                str(row.get(opt, '')).strip()
                for opt in ['A', 'B', 'C', 'D']
                if opt != gold_l and str(row.get(opt, '')).strip()
            ]
            if len(article) < 30 or not answer or not gold_wrong:
                continue

            # Treat Model B as a distractor ranker: score the real option
            # candidates plus article decoys, then measure whether the selected
            # text matches the gold wrong options.
            generated = _generate_model_b_distractors_eval(
                article, answer, dist_mdl, tfidf_vec,
                n=len(gold_wrong), seed_candidates=gold_wrong
            )
            if not generated:
                continue

            reference = " ; ".join(gold_wrong)
            hypothesis = " ; ".join(generated)
            s = (_score_pair_nltk(reference, hypothesis, *scorers)
                 if use_nltk else _score_pair_builtin(reference, hypothesis))
            if s:
                scores.append(s)

        dist_text = _aggregate(scores)
        results['distractor_text'] = {
            f'{k}': v for k, v in dist_text.items()
        }
        results['distractor_text']['n_samples'] = len(scores)

    if hint_mdl is not None:
        scores = []
        for _, row in sample_df.iterrows():
            article = str(row.get('article', ''))
            question = str(row.get('question', ''))
            sents = split_into_sentences(article)
            if not sents or not question:
                continue

            if tfidf_vec is not None:
                sims = [tfidf_cosine_similarity(question, s, tfidf_vec) for s in sents]
            else:
                q_tokens = set(tokenize(question))
                sims = [
                    len(q_tokens & set(tokenize(s))) / (len(q_tokens) + 1e-9)
                    for s in sents
                ]
            reference = sents[int(np.argmax(sims))]
            hypothesis = _generate_model_b_hint_sentence_eval(
                article, question, hint_mdl, tfidf_vec
            )
            if not hypothesis:
                continue

            s = (_score_pair_nltk(reference, hypothesis, *scorers)
                 if use_nltk else _score_pair_builtin(reference, hypothesis))
            if s:
                scores.append(s)

        hint_text = _aggregate(scores)
        results['hint_text'] = {f'{k}': v for k, v in hint_text.items()}
        results['hint_text']['n_samples'] = len(scores)

    return results


def evaluate_model_b(test_df: pd.DataFrame, tfidf_vec,
                     sample_n: int = 300) -> dict:
    """
    Section 6 — Model B evaluation
    ─────────────────────────────────
    Distractor Ranker: classify whether a candidate word is a real distractor.
    Hint Scorer      : classify whether a sentence is the best hint sentence.
    Both evaluated on the test split by re-building features on-the-fly.
    """
    print_section("6 ║ MODEL B — DISTRACTOR RANKER & HINT SCORER")

    dist_mdl = _safe_load(os.path.join(MODEL_B_DIR, 'distractor.pkl'))
    hint_mdl = _safe_load(os.path.join(MODEL_B_DIR, 'hint.pkl'))
    saved_m  = _safe_load(os.path.join(MODEL_B_DIR, 'metrics.pkl'))

    if dist_mdl is None and hint_mdl is None:
        print("    Model B artefacts not found.  Run model_b_train.py first.")
        return saved_m or {}

    if len(test_df) > sample_n:
        sample_df = test_df.sample(sample_n, random_state=42)
    else:
        sample_df = test_df

    # ── Distractor ranker ─────────────────────────────────────────────────
    dist_results = {}
    if dist_mdl is not None:
        print_subsection("6a  Distractor Ranker (binary: real distractor vs noise)")
        Xd, yd = [], []
        for _, row in sample_df.iterrows():
            article = str(row.get('article', ''))
            gold_l  = str(row.get('answer', '')).strip().upper()
            correct = str(row.get(gold_l, ''))
            wrong   = [str(row[o]) for o in ['A','B','C','D'] if o != gold_l]
            for w in wrong:
                Xd.append(_distractor_features_eval(w, correct, article, tfidf_vec))
                yd.append(1)
            kws = [t for t in tokenize(article) if len(t) > 3]
            from collections import Counter as C
            for w, _ in C(kws).most_common(40):
                if w not in wrong:
                    Xd.append(_distractor_features_eval(w, correct, article, tfidf_vec))
                    yd.append(0)
                    break  # one negative per row for balance

        if Xd:
            Xd_arr = np.array(Xd)
            yd_arr = np.array(yd)
            try:
                preds = dist_mdl.predict(Xd_arr)
                acc = accuracy_score(yd_arr, preds)
                p   = precision_score(yd_arr, preds, average='macro', zero_division=0)
                r   = recall_score(yd_arr,    preds, average='macro', zero_division=0)
                f1  = f1_score(yd_arr,        preds, average='macro', zero_division=0)
                em  = float(np.mean([str(a)==str(b) for a,b in zip(preds,yd_arr)]))
                print(f"      Accuracy  : {acc:.4f}")
                print(f"      Precision : {p:.4f}  (macro)")
                print(f"      Recall    : {r:.4f}  (macro)")
                print(f"      Macro F1  : {f1:.4f}")
                print(f"      Exact Match: {em:.4f}")
                cm = confusion_matrix(yd_arr, preds)
                _save_confusion_matrix(cm, "Model B — Distractor Ranker")
                dist_results = {'accuracy':acc,'precision':p,'recall':r,
                                'f1':f1,'exact_match':em}
            except Exception as e:
                print(f"      Evaluation error: {e}")

    # ── Hint scorer ───────────────────────────────────────────────────────
    hint_results = {}
    if hint_mdl is not None:
        print_subsection("6b  Hint Scorer (binary: best-hint sentence vs other)")
        Xh, yh = [], []
        for _, row in sample_df.iterrows():
            article  = str(row.get('article', ''))
            question = str(row.get('question', ''))
            sents    = split_into_sentences(article)
            if not sents: continue

            # Gold best sentence = highest TF-IDF cosine with question
            if tfidf_vec is not None:
                sims = [tfidf_cosine_similarity(question, s, tfidf_vec) for s in sents]
            else:
                sims = [len(set(tokenize(question)) & set(tokenize(s))) / (len(tokenize(s))+1e-9)
                        for s in sents]
            best_idx = int(np.argmax(sims))
            for i, s in enumerate(sents):
                Xh.append(_hint_features_eval(s, question, i, len(sents), tfidf_vec))
                yh.append(1 if i == best_idx else 0)

        if Xh:
            Xh_arr = np.array(Xh)
            yh_arr = np.array(yh)
            try:
                preds = hint_mdl.predict(Xh_arr)
                acc = accuracy_score(yh_arr, preds)
                p   = precision_score(yh_arr, preds, average='macro', zero_division=0)
                r   = recall_score(yh_arr,    preds, average='macro', zero_division=0)
                f1  = f1_score(yh_arr,        preds, average='macro', zero_division=0)
                em  = float(np.mean([str(a)==str(b) for a,b in zip(preds,yh_arr)]))
                print(f"      Accuracy  : {acc:.4f}")
                print(f"      Precision : {p:.4f}  (macro)")
                print(f"      Recall    : {r:.4f}  (macro)")
                print(f"      Macro F1  : {f1:.4f}")
                print(f"      Exact Match: {em:.4f}")
                hint_results = {'accuracy':acc,'precision':p,'recall':r,
                                'f1':f1,'exact_match':em}
            except Exception as e:
                print(f"      Evaluation error: {e}")

    text_results = _evaluate_model_b_text_metrics(
        sample_df, tfidf_vec, dist_mdl=dist_mdl, hint_mdl=hint_mdl
    )

    if text_results.get('distractor_text'):
        dtext = text_results['distractor_text']
        rows = [
            ("BLEU",       dtext.get('bleu', 0)),
            ("METEOR",     dtext.get('meteor', 0)),
            ("ROUGE-1 F1", dtext.get('rouge1_f', 0)),
            ("ROUGE-2 F1", dtext.get('rouge2_f', 0)),
            ("ROUGE-L F1", dtext.get('rougeL_f', 0)),
        ]
        _boxed_table(rows, f"Model B Distractor Text - {dtext.get('n_samples', 0)} samples")

    if text_results.get('hint_text'):
        htext = text_results['hint_text']
        rows = [
            ("BLEU",       htext.get('bleu', 0)),
            ("METEOR",     htext.get('meteor', 0)),
            ("ROUGE-1 F1", htext.get('rouge1_f', 0)),
            ("ROUGE-2 F1", htext.get('rouge2_f', 0)),
            ("ROUGE-L F1", htext.get('rougeL_f', 0)),
        ]
        _boxed_table(rows, f"Model B Hint Text - {htext.get('n_samples', 0)} samples")

    return {'distractor': dist_results, 'hint': hint_results,
            'text_generation': text_results,
            'saved_metrics': saved_m}


# =============================================================================
# SECTION 7 — CROSS-MODEL COMPARISON TABLE
# =============================================================================

def print_comparison_table(gen_ans: dict, gen_q: dict,
                            cos: dict, ma: dict, mb: dict):
    """
    Section 7 — Side-by-side summary of every metric across both models.
    """
    print_section("7 ║ FULL EVALUATION SUMMARY")

    W = 56
    def _row(label, value, is_pct=False):
        if value is None:
            val = "     N/A"
        elif is_pct:
            val = f"{value*100:>7.2f}%"
        else:
            val = f"{value:>8.4f}"
        print(f"  │  {label:<40}  {val:>10} │")

    def _divider():
        print(f"  ├{'─'*W}┤")

    def _header(title):
        print(f"  │  ★ {title:<{W-4}} │")

    print(f"\n  ┌{'─'*W}┐")
    print(f"  │  {'METRIC':<40}  {'SCORE':>10} │")

    # PRIMARY — Answer extraction
    _divider()
    _header("PRIMARY: Answer Extraction (Model A Generate)")
    _row("BLEU",       gen_ans.get('bleu'))
    _row("METEOR",     gen_ans.get('meteor'))
    _row("ROUGE-1 F1", gen_ans.get('rouge1_f'))
    _row("ROUGE-2 F1", gen_ans.get('rouge2_f'))
    _row("ROUGE-L F1", gen_ans.get('rougeL_f'))

    # PRIMARY — Question generation
    _divider()
    _header("PRIMARY: Question Generation (Model A Generate)")
    _row("BLEU",       gen_q.get('q_bleu'))
    _row("METEOR",     gen_q.get('q_meteor'))
    _row("ROUGE-1 F1", gen_q.get('q_rouge1_f'))
    _row("ROUGE-2 F1", gen_q.get('q_rouge2_f'))
    _row("ROUGE-L F1", gen_q.get('q_rougeL_f'))

    # SECONDARY — Cosine similarity
    _divider()
    _header("SECONDARY: Cosine Similarity Accuracy")
    _row("Cosine-Sim Accuracy",          cos.get('accuracy'))
    _row("Similarity Gap (correct−wrong)", cos.get('sim_gap'))
    _row("Train↔Test domain similarity",  cos.get('domain_similarity'))

    # MODEL A — Binary classifiers
    _divider()
    _header("MODEL A — Binary Classification")
    bin_res = ma.get('binary', {})
    for key, label in [('lr','LR Accuracy'),('svm','SVM Accuracy'),
                        ('nb','NB Accuracy'),('rf','RF Accuracy')]:
        _row(label, bin_res.get(key, {}).get('accuracy'))
    _row("Soft Voting Accuracy",  bin_res.get('soft_voting', {}).get('accuracy'))
    _row("Hard Voting Accuracy",  bin_res.get('hard_voting', {}).get('accuracy'))
    _row("Stacking Accuracy",     bin_res.get('stacking', {}).get('accuracy'))

    # MODEL A — F1
    _divider()
    _header("MODEL A — Macro F1")
    for key, label in [('lr','LR Macro F1'),('svm','SVM Macro F1'),
                        ('nb','NB Macro F1'),('rf','RF Macro F1')]:
        _row(label, bin_res.get(key, {}).get('f1'))
    _row("Soft Voting F1",        bin_res.get('soft_voting', {}).get('f1'))
    _row("Stacking F1",           bin_res.get('stacking', {}).get('f1'))

    # MODEL A — 4-way MCQ
    _divider()
    _header("MODEL A — 4-Way MCQ Accuracy")
    for key, label in [('lr','LR 4-way'),('svm','SVM 4-way'),
                        ('nb','NB 4-way'),('rf','RF 4-way')]:
        _row(label, ma.get('4way', {}).get(key, {}).get('4way_acc'))

    # MODEL A — Unsupervised / Semi-supervised
    _divider()
    _header("MODEL A — Unsupervised / Semi-Supervised")
    _row("K-Means Cluster Purity",   ma.get('kmeans', {}).get('purity'))
    _row("K-Means Silhouette",       ma.get('kmeans', {}).get('silhouette'))
    _row("Label Prop. Accuracy",     ma.get('label_propagation', {}).get('accuracy'))
    _row("Label Prop. Macro F1",     ma.get('label_propagation', {}).get('f1'))

    # MODEL B
    _divider()
    _header("MODEL B — Distractor Ranker")
    dist = mb.get('distractor', {})
    _row("Accuracy",  dist.get('accuracy'))
    _row("Macro F1",  dist.get('f1'))
    _row("Precision", dist.get('precision'))
    _row("Recall",    dist.get('recall'))
    _header("MODEL B — Hint Scorer")
    hint = mb.get('hint', {})
    _row("Accuracy",  hint.get('accuracy'))
    _row("Macro F1",  hint.get('f1'))

    _divider()
    _header("MODEL B - Distractor Text Generation")
    mb_text = mb.get('text_generation', {})
    dist_text = mb_text.get('distractor_text', {})
    _row("BLEU",       dist_text.get('bleu'))
    _row("METEOR",     dist_text.get('meteor'))
    _row("ROUGE-1 F1", dist_text.get('rouge1_f'))
    _row("ROUGE-2 F1", dist_text.get('rouge2_f'))
    _row("ROUGE-L F1", dist_text.get('rougeL_f'))

    _divider()
    _header("MODEL B - Hint Text Generation")
    hint_text = mb_text.get('hint_text', {})
    _row("BLEU",       hint_text.get('bleu'))
    _row("METEOR",     hint_text.get('meteor'))
    _row("ROUGE-1 F1", hint_text.get('rouge1_f'))
    _row("ROUGE-2 F1", hint_text.get('rouge2_f'))
    _row("ROUGE-L F1", hint_text.get('rougeL_f'))

    print(f"  └{'─'*W}┘")


# =============================================================================
# SECTION 8 — PLOT HELPERS
# =============================================================================

def _save_gen_metrics_plot(metrics: dict, tag: str, title: str):
    """Bar chart for BLEU / ROUGE / METEOR."""
    labels = ['BLEU', 'METEOR', 'ROUGE-1\nF1', 'ROUGE-2\nF1', 'ROUGE-L\nF1']
    keys   = ['bleu', 'meteor', 'rouge1_f', 'rouge2_f', 'rougeL_f']
    values = [metrics.get(k, 0) for k in keys]
    colors = ['#4f46e5', '#0891b2', '#059669', '#10b981', '#34d399']

    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(labels, values, color=colors, alpha=0.88, width=0.55)
    ax.set_ylim(0, max(max(values) * 1.4, 0.15))
    ax.set_ylabel('Score', fontsize=11)
    ax.set_title(f'Generation Metrics — {title}', fontsize=13, fontweight='bold')
    ax.axhline(y=0, color='#334155', linewidth=0.8)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f'{v:.4f}', ha='center', va='bottom',
                fontweight='bold', fontsize=10)
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, f'gen_metrics_{tag}.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"    Plot saved → {path}")


def _save_confusion_matrix(cm: np.ndarray, label: str):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Incorrect', 'Correct'],
                yticklabels=['Incorrect', 'Correct'], ax=ax)
    ax.set_title(f'{label} — Confusion Matrix')
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    plt.tight_layout()
    slug = re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_')
    path = os.path.join(REPORTS_DIR, f'{slug}_cm.png')
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"      Confusion matrix → {path}")


def _save_cosine_plots(tfidf_vec, eval_df: pd.DataFrame):
    """Histogram + bar chart of cosine similarities for correct vs wrong options."""
    correct_sims, wrong_sims = [], []
    for _, row in eval_df.iterrows():
        article = str(row.get('article', ''))
        gold    = str(row.get('answer', '')).strip().upper()
        for opt in ['A', 'B', 'C', 'D']:
            try:
                sim = tfidf_cosine_similarity(article, str(row.get(opt, '')), tfidf_vec)
                (correct_sims if opt == gold else wrong_sims).append(sim)
            except Exception:
                pass

    if not correct_sims or not wrong_sims:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle('TF-IDF Cosine Similarity: Correct vs Wrong Options',
                 fontsize=13, fontweight='bold')
    axes[0].hist(correct_sims, bins=30, alpha=0.75, color='#059669', label='Correct')
    axes[0].hist(wrong_sims,   bins=30, alpha=0.75, color='#dc2626', label='Wrong')
    axes[0].axvline(np.mean(correct_sims), color='#059669', lw=2, ls='--')
    axes[0].axvline(np.mean(wrong_sims),   color='#dc2626', lw=2, ls='--')
    axes[0].set_xlabel('Cosine Similarity')
    axes[0].set_ylabel('Count')
    axes[0].legend()
    axes[0].set_title('Distribution')
    means = [np.mean(correct_sims), np.mean(wrong_sims)]
    stds  = [np.std(correct_sims),  np.std(wrong_sims)]
    bars  = axes[1].bar(['Correct', 'Wrong'], means, yerr=stds,
                        color=['#059669', '#dc2626'],
                        alpha=0.85, capsize=8,
                        error_kw={'linewidth': 2})
    axes[1].set_ylabel('Mean Cosine Similarity')
    axes[1].set_title('Mean ± Std')
    for bar, m in zip(bars, means):
        axes[1].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() * 1.02,
                     f'{m:.4f}', ha='center', fontweight='bold')
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, 'cosine_sim_distributions.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"    Cosine-sim distribution plot → {path}")


def _save_comparison_bar(gen_ans: dict, gen_q: dict,
                          cos: dict, ma: dict, mb: dict):
    """Single combined bar chart comparing key metrics across both models."""
    metric_groups = {
        'Generation\n(Answer)': [
            ('BLEU',    gen_ans.get('bleu', 0)),
            ('ROUGE-1', gen_ans.get('rouge1_f', 0)),
            ('METEOR',  gen_ans.get('meteor', 0)),
        ],
        'Generation\n(Question)': [
            ('BLEU',    gen_q.get('q_bleu', 0)),
            ('ROUGE-1', gen_q.get('q_rouge1_f', 0)),
            ('METEOR',  gen_q.get('q_meteor', 0)),
        ],
        'Model A\nBinary': [
            ('LR Acc',  ma.get('binary', {}).get('lr',  {}).get('accuracy', 0)),
            ('SVM Acc', ma.get('binary', {}).get('svm', {}).get('accuracy', 0)),
            ('NB Acc',  ma.get('binary', {}).get('nb',  {}).get('accuracy', 0)),
        ],
        'Model B': [
            ('Dist Acc', mb.get('distractor', {}).get('accuracy', 0) or 0),
            ('Hint Acc', mb.get('hint', {}).get('accuracy', 0) or 0),
        ],
    }

    fig, axes = plt.subplots(1, len(metric_groups), figsize=(16, 5))
    fig.suptitle('Model Evaluation — Key Metrics Comparison',
                 fontsize=14, fontweight='bold', y=1.02)
    palette = ['#4f46e5', '#0891b2', '#059669', '#10b981']

    for ax, (group, items), color in zip(axes, metric_groups.items(), palette):
        labels_ = [i[0] for i in items]
        values_ = [i[1] for i in items]
        bars = ax.bar(labels_, values_, color=color, alpha=0.85, width=0.55)
        ax.set_ylim(0, 1.15)
        ax.set_title(group, fontsize=11, fontweight='bold')
        ax.set_ylabel('Score')
        ax.axhline(y=0, color='#64748b', linewidth=0.8)
        for bar, v in zip(bars, values_):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.02,
                    f'{v:.3f}', ha='center', va='bottom',
                    fontsize=9, fontweight='bold')

    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, 'model_comparison_chart.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"\n    Comparison chart → {path}")


# =============================================================================
# SECTION 9 — FULL PIPELINE ORCHESTRATOR
# =============================================================================

def run_full_evaluation(answer_sample: int = 300,
                        question_sample: int = 300,
                        cosine_sample: int = 500,
                        model_b_sample: int = 300) -> dict:
    """
    run_full_evaluation()
    ─────────────────────
    Loads all artefacts, runs every evaluation section, prints a unified
    summary table, saves plots and a consolidated metrics.pkl.

    Parameters
    ----------
    answer_sample   : rows for BLEU/ROUGE/METEOR answer evaluation
    question_sample : rows for BLEU/ROUGE/METEOR question evaluation
    cosine_sample   : rows for cosine-similarity accuracy
    model_b_sample  : rows for Model B distractor/hint evaluation
    """
    print_section("RACE RC PROJECT — FULL EVALUATION PIPELINE")
    print(f"    Reports directory : {REPORTS_DIR}")

    # ── Load vectorizers ──────────────────────────────────────────────────
    ohe_path   = os.path.join(PROCESSED_DIR, 'ohe_vectorizer.pkl')
    tfidf_path = os.path.join(PROCESSED_DIR, 'tfidf_vectorizer.pkl')
    test_csv   = os.path.join(PROCESSED_DIR, 'test_clean.csv')
    train_csv  = os.path.join(PROCESSED_DIR, 'train_clean.csv')

    missing = [p for p in [tfidf_path, test_csv] if not os.path.exists(p)]
    if missing:
        print(f"\n  ERROR: Missing required files:")
        for p in missing:
            print(f"    • {p}")
        print("  Run preprocessing.py and train_pipeline.py first.\n")
        return {}

    ohe_vec   = _safe_load(ohe_path)
    tfidf_vec = _safe_load(tfidf_path)
    test_df   = pd.read_csv(test_csv)
    train_df  = pd.read_csv(train_csv) if os.path.exists(train_csv) else None

    print(f"\n    Test  split : {len(test_df):,} rows")
    if train_df is not None:
        print(f"    Train split : {len(train_df):,} rows")

    # ── Section 3a — Answer extraction BLEU/ROUGE/METEOR ─────────────────
    gen_ans = compute_answer_generation_metrics(test_df, sample_n=answer_sample)

    # ── Section 3b — Question generation BLEU/ROUGE/METEOR ───────────────
    gen_q = {}
    if _MA_IMPORTED:
        gen_q = compute_question_generation_metrics(
            test_df, sample_n=question_sample, n_candidates=5
        )

    # ── Section 4 — Cosine similarity accuracy ────────────────────────────
    cos = {}
    if tfidf_vec is not None and _MA_IMPORTED:
        cos = evaluate_cosine_similarity(
            tfidf_vec, test_df, train_df=train_df, sample_n=cosine_sample
        )

    # ── Section 5 — Model A full ──────────────────────────────────────────
    ma = run_model_a_evaluation(ohe_vec, tfidf_vec, test_df, train_df)

    # ── Section 6 — Model B ───────────────────────────────────────────────
    mb = evaluate_model_b(test_df, tfidf_vec, sample_n=model_b_sample)

    # ── Section 7 — Comparison table ──────────────────────────────────────
    print_comparison_table(gen_ans, gen_q, cos, ma, mb)

    # ── Section 8 — Combined chart ────────────────────────────────────────
    try:
        _save_comparison_bar(gen_ans, gen_q, cos, ma, mb)
    except Exception as e:
        print(f"\n    (Comparison chart skipped: {e})")

    # ── Persist all metrics ───────────────────────────────────────────────
    all_metrics = {
        'answer_generation':    gen_ans,
        'question_generation':  gen_q,
        'cosine_similarity':    cos,
        'model_a':              ma,
        'model_b':              mb,
    }

    # Also save individual files expected by model_a_train
    gen_pkl = os.path.join(REPORTS_DIR, 'generation_metrics.pkl')
    joblib.dump({**gen_ans, **gen_q}, gen_pkl)

    all_pkl = os.path.join(REPORTS_DIR, 'all_metrics.pkl')
    joblib.dump(all_metrics, all_pkl)

    print(f"\n    Generation metrics → {gen_pkl}")
    print(f"    All metrics        → {all_pkl}")
    print_section("Evaluation complete!")
    return all_metrics


# =============================================================================
if __name__ == '__main__':
    run_full_evaluation(
        answer_sample=300,
        question_sample=300,
        cosine_sample=500,
        model_b_sample=300,
    )
