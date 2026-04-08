"""
ML Training Pipeline — Arabic Emotion Classifier
==================================================
Trains Logistic Regression, Naive Bayes, SVM, and Random Forest on
the Quran emotions dataset. Selects the best model by macro F1-score
and serialises it alongside the TF-IDF vectorizer.

v3 improvements targeting F1 gain from ~0.35:
  1. Feature text = tafsir_clean + preprocessed ayah_ar  (richer signal)
  2. Sample weights = class-balance weight × normalised emotion_score
     (rare classes AND high-confidence labels get amplified together)
  3. Manual stratified CV so sample_weight is correctly sliced per fold
  4. Vectorizer: max_df=0.90 to strip corpus-wide common terms, max_features=20k
  5. Random Forest uses more trees (200) with no depth cap
  6. Minimum class threshold lowered to 5 to retain more emotion classes
  7. Accuracy added alongside F1 / Precision / Recall in comparison CSV

Usage:
    python -m ml.train
    python ml/train.py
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

from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    classification_report, f1_score,
    precision_score, recall_score, accuracy_score,
)
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from ml.preprocess import preprocess

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR         = pathlib.Path(__file__).parent.parent
DATA_PATH        = BASE_DIR.parent / 'data' / 'quran_emotions_tagged.csv'
MODELS_DIR       = BASE_DIR / 'models'
MODELS_DIR.mkdir(exist_ok=True)

VECTORIZER_PATH  = MODELS_DIR / 'tfidf_vectorizer.joblib'
MODEL_PATH       = MODELS_DIR / 'best_model.joblib'
LABEL_PATH       = MODELS_DIR / 'label_classes.joblib'
DATASET_PATH     = MODELS_DIR / 'dataset.joblib'
COMPARISON_PATH  = MODELS_DIR / 'model_comparison.csv'

# Minimum samples per class to keep in training
MIN_CLASS_SAMPLES = 5


# ---------------------------------------------------------------------------
# Step 1 — Load dataset
# ---------------------------------------------------------------------------

def load_dataset(path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {'ayah_ar', 'tafsir', 'emotion_ar', 'emotion_en', 'emotion_score'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df.dropna(subset=['tafsir', 'emotion_ar', 'emotion_score'])
    df = df[df['tafsir'].str.strip() != '']
    df = df[df['emotion_ar'].str.strip() != '']
    df = df.reset_index(drop=True)
    print(f"[Dataset] {len(df)} rows  |  columns: {list(df.columns)}")
    return df


# ---------------------------------------------------------------------------
# Step 2 — Extract main_emotion using emotion_score
# ---------------------------------------------------------------------------

def _parse_pipe_floats(s: str) -> list[float]:
    out = []
    for token in str(s).split('|'):
        try:
            out.append(float(token.strip()))
        except ValueError:
            out.append(0.0)
    return out


def extract_main_emotion(df: pd.DataFrame) -> pd.DataFrame:
    """
    Select the emotion label with the highest emotion_score per ayah.
    Adds: main_emotion, main_emotion_en, main_emotion_score.
    """
    df = df.copy()

    def _main_row(row):
        ar_labels = [x.strip() for x in str(row['emotion_ar']).split('|')]
        en_labels = [x.strip() for x in str(row['emotion_en']).split('|')]
        scores    = _parse_pipe_floats(row['emotion_score'])
        # Pad to equal length
        while len(scores) < len(ar_labels):
            scores.append(0.0)
        ar_labels = ar_labels[:len(scores)]
        en_labels = en_labels[:len(scores)]
        if not ar_labels:
            return '', '', 0.0
        idx = int(np.argmax(scores))
        en = en_labels[idx] if idx < len(en_labels) else ''
        return ar_labels[idx], en, scores[idx]

    extracted = df.apply(_main_row, axis=1, result_type='expand')
    df['main_emotion']       = extracted[0]
    df['main_emotion_en']    = extracted[1]
    df['main_emotion_score'] = extracted[2].astype(float)

    df = df[df['main_emotion'].str.strip() != ''].reset_index(drop=True)
    print(f"[Emotions] {len(df)} rows  |  {df['main_emotion'].nunique()} unique emotions")
    return df


# ---------------------------------------------------------------------------
# Step 3 — Preprocess + build enriched feature text
# ---------------------------------------------------------------------------

def build_feature_text(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct feature_text = tafsir_clean + " " + preprocess(ayah_ar).

    Why: tafsir is rich explanatory text; ayah_ar carries the raw Quranic
    vocabulary that defines each emotion category.  Combining both doubles
    the discriminative signal per sample without touching ayah_ar in-place.
    """
    print("[Preprocess] Building feature text (tafsir + ayah) ...")
    df = df.copy()

    # tafsir preprocessing (already done in prior versions; redo cleanly)
    df['tafsir_clean']   = df['tafsir'].apply(preprocess)
    # preprocess a COPY of ayah_ar — original column never modified
    df['ayah_ar_clean']  = df['ayah_ar'].apply(preprocess)

    df['feature_text'] = (
        df['tafsir_clean'].fillna('') + ' ' + df['ayah_ar_clean'].fillna('')
    ).str.strip()

    # Drop rows with empty feature text
    df = df[df['feature_text'] != ''].reset_index(drop=True)
    print(f"[Preprocess] {len(df)} rows after text construction")
    return df


# ---------------------------------------------------------------------------
# Step 4 — Sample weights
# ---------------------------------------------------------------------------

def compute_sample_weights(y: pd.Series, emotion_scores: pd.Series) -> np.ndarray:
    """
    Combine two weighting signals:
      1. Class-balance weight  — corrects majority-class dominance
      2. Normalised emotion_score — amplifies high-confidence labels

    Formula: w_i = class_weight(y_i) × normalised_score_i

    Result: samples in rare classes with high emotion_score have the
    greatest influence on learning.
    """
    # Class-balance weights (mirrors class_weight='balanced')
    class_w = compute_sample_weight('balanced', y)

    # Normalise emotion_score to [0.5, 1.5] so no sample gets weight = 0
    s = emotion_scores.values.astype(float)
    s_range = s.max() - s.min()
    if s_range > 0:
        norm_s = 0.5 + (s - s.min()) / s_range  # [0.5, 1.5]
    else:
        norm_s = np.ones_like(s)

    return (class_w * norm_s).astype(float)


# ---------------------------------------------------------------------------
# Step 5 — TF-IDF vectorizer
# ---------------------------------------------------------------------------

def build_vectorizer() -> TfidfVectorizer:
    """
    Word unigrams + bigrams on the enriched feature_text.
    max_df=0.90 strips terms present in 90 %+ of documents (uninformative).
    min_df=2 ignores hapax legomena.
    sublinear_tf dampens very frequent terms within a document.
    """
    return TfidfVectorizer(
        analyzer='word',
        ngram_range=(1, 2),
        max_features=20_000,
        min_df=2,
        max_df=0.90,
        sublinear_tf=True,
    )


# ---------------------------------------------------------------------------
# Step 6 — Model definitions  (class_weight removed — handled via sample_weight)
# ---------------------------------------------------------------------------

MODELS: dict = {
    'Logistic Regression': LogisticRegression(
        C=1.0, max_iter=1000, solver='lbfgs', random_state=42,
    ),
    'Naive Bayes': MultinomialNB(alpha=0.3),
    'SVM (LinearSVC)': LinearSVC(
        C=1.0, max_iter=3000, random_state=42,
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=200, max_depth=None, random_state=42, n_jobs=-1,
    ),
}


# ---------------------------------------------------------------------------
# Step 7 — Train + evaluate with proper sample_weight CV
# ---------------------------------------------------------------------------

def _fit_with_weights(clf, X, y, sw):
    """Fit classifier with sample_weight where supported."""
    try:
        clf.fit(X, y, sample_weight=sw)
    except TypeError:
        clf.fit(X, y)


def train_and_evaluate(
    X_texts: pd.Series,
    y: pd.Series,
    sample_weights: np.ndarray,
):
    """
    80/20 stratified split.
    5-fold manual CV with sample_weight sliced per fold.
    Returns (vectorizer, best_clf, best_name).
    """
    print("\n[Training] Stratified 80/20 split ...")
    (X_train_txt, X_test_txt,
     y_train,     y_test,
     sw_train,    _) = train_test_split(
        X_texts, y, sample_weights,
        test_size=0.2, random_state=42, stratify=y,
    )

    vectorizer = build_vectorizer()
    X_train    = vectorizer.fit_transform(X_train_txt)
    X_test     = vectorizer.transform(X_test_txt)

    y_train_arr = np.array(y_train)
    y_test_arr  = np.array(y_test)

    comparison_rows: list[dict] = []
    results:         dict[str, float] = {}
    trained_models:  dict = {}

    header = f"\n{'Model':<25} {'CV F1':<10} {'Test F1':<10} {'Prec':<10} {'Recall':<10} {'Acc'}"
    print(header)
    print('-' * len(header))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, clf_proto in MODELS.items():

        # ---- Manual 5-fold CV with sample_weight ----
        cv_f1_scores = []
        for tr_idx, val_idx in cv.split(X_train, y_train_arr):
            clf_cv = clone(clf_proto)
            _fit_with_weights(clf_cv, X_train[tr_idx], y_train_arr[tr_idx], sw_train[tr_idx])
            y_cv_pred = clf_cv.predict(X_train[val_idx])
            cv_f1_scores.append(
                f1_score(y_train_arr[val_idx], y_cv_pred, average='macro', zero_division=0)
            )
        cv_f1 = float(np.mean(cv_f1_scores))

        # ---- Hold-out evaluation ----
        clf = clone(clf_proto)
        _fit_with_weights(clf, X_train, y_train_arr, sw_train)
        y_pred = clf.predict(X_test)

        test_f1   = f1_score(y_test_arr, y_pred, average='macro',  zero_division=0)
        precision = precision_score(y_test_arr, y_pred, average='macro', zero_division=0)
        recall    = recall_score(y_test_arr, y_pred, average='macro',    zero_division=0)
        accuracy  = accuracy_score(y_test_arr, y_pred)

        print(
            f"{name:<25} {cv_f1:<10.4f} {test_f1:<10.4f} "
            f"{precision:<10.4f} {recall:<10.4f} {accuracy:.4f}"
        )

        results[name]        = test_f1
        trained_models[name] = clf
        comparison_rows.append({
            'model':     name,
            'cv_f1':     round(cv_f1,    4),
            'test_f1':   round(test_f1,  4),
            'precision': round(precision, 4),
            'recall':    round(recall,   4),
            'accuracy':  round(accuracy, 4),
        })

    # Save comparison CSV
    pd.DataFrame(comparison_rows).to_csv(COMPARISON_PATH, index=False)
    print(f"\n[Saved] Model comparison → {COMPARISON_PATH}")

    # Best by test F1
    best_name = max(results, key=results.get)
    best_clf  = trained_models[best_name]
    best_f1   = results[best_name]
    print(f"\n[Best] {best_name}  —  Test Macro F1 = {best_f1:.4f}")

    # Detailed report for best model
    print("\n[Classification Report — Best Model]")
    print(classification_report(y_test_arr, best_clf.predict(X_test), zero_division=0))

    return vectorizer, best_clf, best_name


# ---------------------------------------------------------------------------
# Step 8 — Save artefacts
# ---------------------------------------------------------------------------

def save_artefacts(vectorizer, model, label_classes, df_clean):
    joblib.dump(vectorizer,    VECTORIZER_PATH)
    joblib.dump(model,         MODEL_PATH)
    joblib.dump(label_classes, LABEL_PATH)
    joblib.dump(df_clean,      DATASET_PATH)
    print(f"\n[Saved] Vectorizer  → {VECTORIZER_PATH}")
    print(f"[Saved] Model       → {MODEL_PATH}")
    print(f"[Saved] Labels      → {LABEL_PATH}")
    print(f"[Saved] Dataset     → {DATASET_PATH}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print("  Arabic Emotion Classifier — Training Pipeline v3")
    print("=" * 65)

    # 1. Load
    df = load_dataset(DATA_PATH)

    # 2. Extract main_emotion via emotion_score
    df = extract_main_emotion(df)

    # 3. Build enriched feature text (tafsir + ayah)
    df = build_feature_text(df)

    # 4. Filter low-frequency classes
    class_counts  = df['main_emotion'].value_counts()
    valid_classes = class_counts[class_counts >= MIN_CLASS_SAMPLES].index
    df = df[df['main_emotion'].isin(valid_classes)].reset_index(drop=True)

    X_texts        = df['feature_text']
    y              = df['main_emotion']
    emotion_scores = df['main_emotion_score']

    print(f"\n[Labels] {y.nunique()} classes  |  {len(y)} samples after threshold={MIN_CLASS_SAMPLES}")
    print(f"[Labels] Distribution:\n{y.value_counts().to_string()}\n")

    # 5. Compute sample weights
    sample_weights = compute_sample_weights(y, emotion_scores)
    print(f"[Weights] min={sample_weights.min():.3f}  max={sample_weights.max():.3f}  "
          f"mean={sample_weights.mean():.3f}")

    # 6+7. Train and evaluate
    vectorizer, best_model, best_name = train_and_evaluate(X_texts, y, sample_weights)

    # 8. Re-fit best model on ALL data before saving
    print("\n[Final] Re-fitting best model on full dataset ...")
    vec_full = build_vectorizer()
    X_all    = vec_full.fit_transform(X_texts)
    _fit_with_weights(best_model, X_all, np.array(y), sample_weights)

    label_classes = sorted(y.unique().tolist())

    # 9. Save
    save_artefacts(vec_full, best_model, label_classes, df)

    print("\n[Done] Training pipeline complete.")


if __name__ == '__main__':
    main()
