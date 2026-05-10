"""
train_pipeline.py
─────────────────────────────────────────────────────────────────────────────
Single-entry-point training script — works on both local machines and
Google Colab (with or without a T4 GPU).

Usage
─────
  Local:
    python train_pipeline.py

  Google Colab (after mounting Drive):
    !python train_pipeline.py --base /content/drive/MyDrive/race_rc_project

  Skip a stage:
    python train_pipeline.py --skip-preprocess   # reuse existing processed data
    python train_pipeline.py --skip-modelb       # skip Model B training

  Limit rows for fast testing:
    python train_pipeline.py --data-size 5000

Stages
──────
  1. Preprocessing  → data/processed/
  2. Model A        → models/model_a/traditional/   (LR, SVM, NB, K-Means)
  3. Model B        → models/model_b/traditional/   (distractor ranker, hint scorer)
  4. Evaluation     → BLEU / ROUGE / METEOR (primary) + cosine similarity + 4-way MCQ
"""

import argparse
import os
import sys
import time

# ─────────────────────────────────────────────────────────────────────────────
# ARGUMENT PARSING
# ─────────────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description='RACE RC Project — Training Pipeline')
parser.add_argument('--base',           type=str,  default=None,
                    help='Project base directory (use for Colab: /content/drive/MyDrive/race_rc_project)')
parser.add_argument('--data-size',      type=int,  default=None,
                    help='Max rows to load (None = all). Try 5000 for a quick run.')
parser.add_argument('--skip-preprocess', action='store_true',
                    help='Skip preprocessing if data/processed/ already exists.')
parser.add_argument('--skip-modela',    action='store_true',
                    help='Skip Model A training.')
parser.add_argument('--skip-modelb',    action='store_true',
                    help='Skip Model B training.')
parser.add_argument('--ohe-features',   type=int,  default=10000,
                    help='OHE vocabulary size (default 10000).')
parser.add_argument('--tfidf-features', type=int,  default=10000,
                    help='TF-IDF vocabulary size (default 10000).')
args = parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# PATH SETUP
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR   = args.base or SCRIPT_DIR
SRC_DIR    = os.path.join(BASE_DIR, 'src')

sys.path.insert(0, SRC_DIR)

# Patch the BASE_DIR used by preprocessing so paths resolve correctly on Colab
import preprocessing as _pp
_pp.BASE_DIR   = BASE_DIR
_pp.RAW_DIR    = os.path.join(BASE_DIR, 'data', 'raw')
_pp.PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
os.makedirs(_pp.PROCESSED_DIR, exist_ok=True)

if args.data_size is not None:
    _pp.DATA_SIZE = args.data_size


# ─────────────────────────────────────────────────────────────────────────────
# BANNER
# ─────────────────────────────────────────────────────────────────────────────

def banner(title):
    print(f"\n{'═' * 60}")
    print(f"  {title}")
    print(f"{'═' * 60}")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1 — PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

banner("STAGE 1 — PREPROCESSING")

if args.skip_preprocess:
    processed = os.path.join(_pp.PROCESSED_DIR, 'X_train_ohe.npz')
    if os.path.exists(processed):
        print("  Skipped (--skip-preprocess; processed files found)")
    else:
        print("  WARNING: --skip-preprocess set but no processed data found. Running anyway.")
        args.skip_preprocess = False

if not args.skip_preprocess:
    t0 = time.time()
    from preprocessing import run_preprocessing
    run_preprocessing(
        max_ohe_features=args.ohe_features,
        max_tfidf_features=args.tfidf_features,
    )
    print(f"\n  Preprocessing done in {time.time() - t0:.1f}s")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 2 — MODEL A
# ─────────────────────────────────────────────────────────────────────────────

banner("STAGE 2 — MODEL A  (LR · SVM · NB · K-Means · Ensemble)")

if args.skip_modela:
    print("  Skipped (--skip-modela)")
else:
    t0 = time.time()
    from model_a_train import train_all as train_a
    train_a()
    print(f"\n  Model A done in {time.time() - t0:.1f}s")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 3 — MODEL B
# ─────────────────────────────────────────────────────────────────────────────

banner("STAGE 3 — MODEL B  (Distractor Ranker · Hint Scorer)")

if args.skip_modelb:
    print("  Skipped (--skip-modelb)")
else:
    t0 = time.time()
    from model_b_train import train_all as train_b
    train_b()
    print(f"\n  Model B done in {time.time() - t0:.1f}s")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 4 — FINAL EVALUATION SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

banner("STAGE 4 — FINAL EVALUATION SUMMARY")

import pickle
import pandas as pd
import numpy as np
from scipy.sparse import load_npz
import joblib

try:
    P = _pp.PROCESSED_DIR
    ohe_path   = os.path.join(P, 'ohe_vectorizer.pkl')
    tfidf_path = os.path.join(P, 'tfidf_vectorizer.pkl')
    test_csv   = os.path.join(P, 'test_clean.csv')
    train_csv  = os.path.join(P, 'train_clean.csv')
    REPORTS_DIR = os.path.join(P, 'reports')
    os.makedirs(REPORTS_DIR, exist_ok=True)

    missing = [p for p in [ohe_path, tfidf_path, test_csv] if not os.path.exists(p)]
    if missing:
        print(f"  Skipping evaluation — missing files: {missing}")
    else:
        with open(ohe_path,   'rb') as f: ohe_vec   = pickle.load(f)
        with open(tfidf_path, 'rb') as f: tfidf_vec = pickle.load(f)

        test_df  = pd.read_csv(test_csv)
        eval_df  = test_df.sample(min(300, len(test_df)), random_state=42)

        from model_a_train import (
            cosine_similarity_accuracy, compute_4way_accuracy,
            compute_train_test_domain_similarity,
        )

        MA_DIR = os.path.join(BASE_DIR, 'models', 'model_a', 'traditional')

        # ══════════════════════════════════════════════════════════════════
        # ★ PRIMARY METRICS — BLEU / ROUGE / METEOR (text generation eval)
        # ══════════════════════════════════════════════════════════════════
        print("\n  ★ PRIMARY EVALUATION METRICS (Text Generation Quality)")
        print("    Method : extract_correct_answer(article, question) vs gold answer")
        print("    Sample : up to 300 test questions\n")

        try:
            from evaluate import compute_generation_metrics
            t0 = time.time()
            gen_metrics = compute_generation_metrics(
                test_df=test_df,
                tfidf_vec=tfidf_vec,
                sample_n=300,
            )
            gen_path = os.path.join(REPORTS_DIR, 'generation_metrics.pkl')
            joblib.dump(gen_metrics, gen_path)

            print(f"    BLEU Score    : {gen_metrics.get('bleu', 0):.4f}")
            print(f"    METEOR Score  : {gen_metrics.get('meteor', 0):.4f}")
            print(f"    ROUGE-1 F1    : {gen_metrics.get('rouge1_f', 0):.4f}"
                  f"  (P={gen_metrics.get('rouge1_p',0):.4f}"
                  f"  R={gen_metrics.get('rouge1_r',0):.4f})")
            print(f"    ROUGE-2 F1    : {gen_metrics.get('rouge2_f', 0):.4f}"
                  f"  (P={gen_metrics.get('rouge2_p',0):.4f}"
                  f"  R={gen_metrics.get('rouge2_r',0):.4f})")
            print(f"    ROUGE-L F1    : {gen_metrics.get('rougeL_f', 0):.4f}")
            if 'q_bleu' in gen_metrics:
                print("\n    Question Generation Metrics (best-of-N)")
                print(f"    BLEU Score    : {gen_metrics.get('q_bleu', 0):.4f}")
                print(f"    METEOR Score  : {gen_metrics.get('q_meteor', 0):.4f}")
                print(f"    ROUGE-1 F1    : {gen_metrics.get('q_rouge1_f', 0):.4f}"
                    f"  (P={gen_metrics.get('q_rouge1_p',0):.4f}"
                    f"  R={gen_metrics.get('q_rouge1_r',0):.4f})")
                print(f"    ROUGE-2 F1    : {gen_metrics.get('q_rouge2_f', 0):.4f}"
                    f"  (P={gen_metrics.get('q_rouge2_p',0):.4f}"
                    f"  R={gen_metrics.get('q_rouge2_r',0):.4f})")
                print(f"    ROUGE-L F1    : {gen_metrics.get('q_rougeL_f', 0):.4f}")
            print(f"    Evaluated on  : {gen_metrics.get('n_samples', 0)} samples"
                  f"  ({gen_metrics.get('n_candidates', 0)} with candidates)")
            print(f"    Saved to      : {gen_path}")
            print(f"    Computed in   : {time.time() - t0:.1f}s")

        except Exception as ge:
            print(f"    Generation metrics skipped: {ge}")

        # ══════════════════════════════════════════════════════════════════
        # ★ SECONDARY — Cosine Similarity Accuracy
        # ══════════════════════════════════════════════════════════════════
        print(f"\n  ★ SECONDARY METRIC — COSINE SIMILARITY ACCURACY")
        print(f"    Based on: TF-IDF cosine(article, option) per question")
        cos = cosine_similarity_accuracy(tfidf_vec, eval_df)
        print(f"    Accuracy          : {cos['accuracy']:.4f}")
        print(f"    Avg sim (correct) : {cos['avg_correct_sim']:.4f}")
        print(f"    Avg sim (wrong)   : {cos['avg_wrong_sim']:.4f}")
        print(f"    Similarity gap    : {cos['sim_gap']:.4f}  "
              f"({'correct > wrong ✓' if cos['sim_gap'] > 0 else 'inverted ✗'})")

        # Save cosine metrics for UI
        cos_path = os.path.join(REPORTS_DIR, 'cosine_metrics.pkl')
        joblib.dump(cos, cos_path)

        # ── Domain similarity (test ↔ train) ──────────────────────────────
        if os.path.exists(train_csv):
            train_df   = pd.read_csv(train_csv)
            domain_sim = compute_train_test_domain_similarity(
                train_df, test_df, tfidf_vec, sample_n=200
            )
            print(f"\n  Train↔Test domain similarity: {domain_sim:.4f}")
            print(f"  (measures how in-domain the test articles are)")

        # ══════════════════════════════════════════════════════════════════
        # ★ 4-way MCQ Accuracy per Model
        # ══════════════════════════════════════════════════════════════════
        print(f"\n  ★ 4-way MCQ Accuracy (ML model picks best option):")
        ma_results = {}
        for fname, label in [
            ('logistic_regression.pkl', 'Logistic Regression'),
            ('svm.pkl',                 'SVM               '),
            ('naive_bayes.pkl',         'Naive Bayes       '),
            ('kmeans.pkl',              'K-Means           '),
            ('ensemble.pkl',            'Ensemble (Voting) '),
        ]:
            mp = os.path.join(MA_DIR, fname)
            if os.path.exists(mp):
                model  = joblib.load(mp)
                acc4   = compute_4way_accuracy(model, ohe_vec, eval_df)
                ma_results[label.strip()] = acc4
                print(f"    {label}: {acc4:.4f}")

        # Save model-a summary for UI
        ma_path = os.path.join(REPORTS_DIR, 'model_a_4way.pkl')
        joblib.dump(ma_results, ma_path)

        # ══════════════════════════════════════════════════════════════════
        # ★ Summary Table
        # ══════════════════════════════════════════════════════════════════
        print(f"\n{'─'*60}")
        print(f"  FINAL METRIC SUMMARY")
        print(f"{'─'*60}")
        try:
            print(f"  BLEU Score      : {gen_metrics.get('bleu',   0):.4f}   ← primary")
            print(f"  METEOR Score    : {gen_metrics.get('meteor', 0):.4f}   ← primary")
            print(f"  ROUGE-1 F1      : {gen_metrics.get('rouge1_f',0):.4f}  ← primary")
            print(f"  ROUGE-2 F1      : {gen_metrics.get('rouge2_f',0):.4f}  ← primary")
            print(f"  ROUGE-L F1      : {gen_metrics.get('rougeL_f',0):.4f}  ← primary")
        except NameError:
            print(f"  Generation metrics: not computed (see error above)")
        print(f"  Cosine Accuracy : {cos['accuracy']:.4f}   ← secondary")
        print(f"{'─'*60}")

except Exception as e:
    import traceback
    print(f"  Evaluation skipped due to error: {e}")
    traceback.print_exc()


banner("PIPELINE COMPLETE")
print("  Next step → launch the UI:")
print(f"    streamlit run {os.path.join(BASE_DIR, 'ui', 'app.py')}")
print()
