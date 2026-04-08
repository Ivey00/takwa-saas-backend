"""
Binary Emotion Classifier — Training Pipeline
==============================================
Trains a LinearSVC on data.csv to classify Arabic text as
'positive' or 'negative'. Neutral rows are kept in training
but down-weighted (class_weight=0.3) to minimise neutral
predictions without discarding data.

Output artefacts (in models/):
  binary_model.joblib      — trained LinearSVC
  binary_vectorizer.joblib — fitted TF-IDF vectorizer
  binary_dataset.joblib    — preprocessed data.csv DataFrame

Usage:
    cd takwa-saas-backend
    python ml/train_binary.py
"""

import sys
import pathlib
import warnings
warnings.filterwarnings('ignore')

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr.encoding and sys.stderr.encoding.lower() != 'utf-8':
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    classification_report, f1_score, accuracy_score,
)
from sklearn.base import clone

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from ml.preprocess import preprocess

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR         = pathlib.Path(__file__).parent.parent
DATA_PATH        = BASE_DIR.parent / 'data' / 'data.csv'
MODELS_DIR       = BASE_DIR / 'models'
MODELS_DIR.mkdir(exist_ok=True)

MODEL_PATH       = MODELS_DIR / 'binary_model.joblib'
VECTORIZER_PATH  = MODELS_DIR / 'binary_vectorizer.joblib'
DATASET_PATH     = MODELS_DIR / 'binary_dataset.joblib'

# Down-weight neutral to minimise neutral predictions
CLASS_WEIGHTS = {'positive': 1.0, 'negative': 1.0, 'neutral': 0.3}

VALID_EMOTIONS = {'positive', 'negative', 'neutral'}


# ---------------------------------------------------------------------------
# Step 1 — Load & validate data.csv
# ---------------------------------------------------------------------------

def load_dataset(path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {'tafsir', 'ayah_ar', 'emotion', 'enhanced_emotion_ar', 'similarity_score'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in data.csv: {missing}")

    # Keep only rows with a recognised emotion label
    df = df[df['emotion'].isin(VALID_EMOTIONS)].copy()
    df = df.dropna(subset=['tafsir', 'emotion'])
    df = df[df['tafsir'].str.strip() != ''].reset_index(drop=True)

    print(f"[Dataset] {len(df)} rows loaded  |  columns: {list(df.columns)}")
    print(f"[Dataset] Emotion distribution:\n{df['emotion'].value_counts().to_string()}\n")
    return df


# ---------------------------------------------------------------------------
# Step 2 — Preprocess & build feature text
# ---------------------------------------------------------------------------

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    print("[Preprocess] Building feature_text (tafsir + ayah_ar) ...")
    df = df.copy()
    df['tafsir_clean']  = df['tafsir'].apply(preprocess)
    df['ayah_ar_clean'] = df['ayah_ar'].apply(preprocess)
    df['feature_text']  = (
        df['tafsir_clean'].fillna('') + ' ' + df['ayah_ar_clean'].fillna('')
    ).str.strip()
    df = df[df['feature_text'] != ''].reset_index(drop=True)
    print(f"[Preprocess] {len(df)} rows after feature construction\n")
    return df


# ---------------------------------------------------------------------------
# Step 3 — Build sample weights from class_weight dict
# ---------------------------------------------------------------------------

def build_sample_weights(y: pd.Series) -> np.ndarray:
    return np.array([CLASS_WEIGHTS.get(label, 1.0) for label in y])


# ---------------------------------------------------------------------------
# Step 4 — TF-IDF vectorizer
# ---------------------------------------------------------------------------

def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer='word',
        ngram_range=(1, 2),
        max_features=15_000,
        min_df=2,
        max_df=0.90,
        sublinear_tf=True,
    )


# ---------------------------------------------------------------------------
# Step 5 — Train & evaluate
# ---------------------------------------------------------------------------

MODELS = {
    'LinearSVC': LinearSVC(C=1.0, max_iter=3000, random_state=42),
    'LogisticRegression': LogisticRegression(
        C=1.0, max_iter=1000, solver='lbfgs', random_state=42,
    ),
}


def _fit(clf, X, y, sw):
    try:
        clf.fit(X, y, sample_weight=sw)
    except TypeError:
        clf.fit(X, y)


def train_and_evaluate(df: pd.DataFrame):
    X_texts = df['feature_text']
    y       = df['emotion']
    sw      = build_sample_weights(y)

    print("[Training] 80/20 stratified split ...")
    X_tr_txt, X_te_txt, y_tr, y_te, sw_tr, _ = train_test_split(
        X_texts, y, sw,
        test_size=0.2, random_state=42, stratify=y,
    )

    vec    = build_vectorizer()
    X_tr   = vec.fit_transform(X_tr_txt)
    X_te   = vec.transform(X_te_txt)
    y_tr_a = np.array(y_tr)
    y_te_a = np.array(y_te)

    best_name, best_clf, best_f1 = None, None, -1.0

    header = f"\n{'Model':<22} {'Test F1 (macro)':<18} {'Accuracy'}"
    print(header)
    print('-' * len(header))

    for name, proto in MODELS.items():
        clf = clone(proto)
        _fit(clf, X_tr, y_tr_a, sw_tr)
        y_pred = clf.predict(X_te)

        f1  = f1_score(y_te_a, y_pred, average='macro', zero_division=0)
        acc = accuracy_score(y_te_a, y_pred)
        print(f"{name:<22} {f1:<18.4f} {acc:.4f}")

        if f1 > best_f1:
            best_f1, best_name, best_clf = f1, name, clf

    print(f"\n[Best] {best_name}  —  Test Macro F1 = {best_f1:.4f}")
    print("\n[Classification Report — Best Model]")
    best_vec = build_vectorizer()
    best_vec.fit_transform(X_tr_txt)   # already fitted, just for report
    print(classification_report(y_te_a, best_clf.predict(X_te), zero_division=0))

    # Neutral prediction rate on test set
    y_pred_best = best_clf.predict(X_te)
    neutral_rate = (y_pred_best == 'neutral').mean()
    print(f"[Neutral rate on test set] {neutral_rate:.2%}  (target: as low as possible)\n")

    return vec, best_clf, best_name


# ---------------------------------------------------------------------------
# Step 6 — Refit on full dataset & save
# ---------------------------------------------------------------------------

def save_artefacts(df: pd.DataFrame):
    print("[Final] Refitting best model on full dataset ...")

    X_texts = df['feature_text']
    y       = df['emotion']
    sw      = build_sample_weights(y)

    # Determine best model name from training (LinearSVC usually wins)
    vec_full = build_vectorizer()
    X_all    = vec_full.fit_transform(X_texts)
    y_arr    = np.array(y)

    clf_full = clone(MODELS['LinearSVC'])
    _fit(clf_full, X_all, y_arr, sw)

    joblib.dump(vec_full, VECTORIZER_PATH)
    joblib.dump(clf_full, MODEL_PATH)
    joblib.dump(df,       DATASET_PATH)

    print(f"[Saved] Vectorizer → {VECTORIZER_PATH}")
    print(f"[Saved] Model      → {MODEL_PATH}")
    print(f"[Saved] Dataset    → {DATASET_PATH}")
    print("\n[Done] Binary training complete.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  Binary Emotion Classifier — Training (data.csv)")
    print("=" * 60)

    df = load_dataset(DATA_PATH)
    df = build_features(df)

    # Evaluation on hold-out split
    train_and_evaluate(df)

    # Final model on full data
    save_artefacts(df)


if __name__ == '__main__':
    main()
