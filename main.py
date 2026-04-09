"""
FastAPI Backend — Arabic Emotion-Based Quran Recommendation (v3)
================================================================
Pipeline à deux niveaux :

  Niveau 1 — Classification binaire (positive / negative)
    TF-IDF + LinearSVC entraîné sur data.csv.
    Si "neutral" prédit → fallback embedding : max-sim entre la requête
    et les listes d'émotions positives/négatives (enhanced_context_*.csv).

  Niveau 2 — Similarité sémantique via Sentence-Transformers
    Embeddings de la requête comparés aux embeddings des émotions
    de la colonne enhanced_emotion_ar (classe prédite uniquement).
    Score final = 0.6 × sim_émotion + 0.4 × similarity_score_normalisé

Endpoints:
  POST /predict   → {text} → {emotion_class, matched_emotion_ar, ayahs[]}
  GET  /emotions  → listes des émotions positives + négatives
  GET  /health    → statut du service
"""

import pathlib
import sys

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from ml.preprocess import preprocess
from ml.embed import encode_text, encode_batch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR         = pathlib.Path(__file__).parent
MODELS_DIR       = BASE_DIR / 'models'
DATA_DIR         = BASE_DIR.parent / 'data'

VECTORIZER_PATH  = MODELS_DIR / 'binary_vectorizer.joblib'
MODEL_PATH       = MODELS_DIR / 'binary_model.joblib'
DATASET_PATH     = MODELS_DIR / 'binary_dataset.joblib'

POSITIVE_CSV     = DATA_DIR / 'enhanced_context_positive.csv'
NEGATIVE_CSV     = DATA_DIR / 'enhanced_context_negative.csv'


# ---------------------------------------------------------------------------
# Load artefacts at startup
# ---------------------------------------------------------------------------

def _load(path: pathlib.Path, name: str):
    if not path.exists():
        raise RuntimeError(
            f"[Startup] {name} not found at {path}. "
            "Run `python ml/train_binary.py` first."
        )
    return joblib.load(path)


print("[Startup] Loading ML artefacts ...")
vectorizer         = _load(VECTORIZER_PATH, 'Binary TF-IDF vectorizer')
classifier         = _load(MODEL_PATH,      'Binary classifier')
dataset: pd.DataFrame = _load(DATASET_PATH, 'Dataset (data.csv)')

# Ensure feature_text exists (may be absent if dataset was saved before training)
if 'feature_text' not in dataset.columns:
    if 'tafsir_clean' not in dataset.columns:
        dataset['tafsir_clean'] = dataset['tafsir'].apply(preprocess)
    if 'ayah_ar_clean' not in dataset.columns:
        dataset['ayah_ar_clean'] = dataset['ayah_ar'].apply(preprocess)
    dataset['feature_text'] = (
        dataset['tafsir_clean'].fillna('') + ' ' + dataset['ayah_ar_clean'].fillna('')
    ).str.strip()

# ---------------------------------------------------------------------------
# Load emotion lists
# ---------------------------------------------------------------------------

def _read_emotions(csv_path: pathlib.Path) -> list[str]:
    df = pd.read_csv(csv_path)
    col = [c for c in df.columns if 'emotion_ar' in c.lower()]
    if not col:
        raise RuntimeError(f"Column 'emotion_ar' not found in {csv_path}")
    return df[col[0]].dropna().str.strip().tolist()


positive_emotions: list[str] = _read_emotions(POSITIVE_CSV)
negative_emotions: list[str] = _read_emotions(NEGATIVE_CSV)

# ---------------------------------------------------------------------------
# Pre-compute emotion embeddings (done once at startup)
# ---------------------------------------------------------------------------
print("[Startup] Pre-computing emotion embeddings ...")
pos_embeddings: np.ndarray = encode_batch(positive_emotions)  # (24, 384)
neg_embeddings: np.ndarray = encode_batch(negative_emotions)  # (25, 384)
print(f"[Startup] Positive emotions: {len(positive_emotions)}  |  "
      f"Negative emotions: {len(negative_emotions)}")

# ---------------------------------------------------------------------------
# Build enhanced_emotion_ar → enhanced_emotion_en lookup
# ---------------------------------------------------------------------------
_ar_en_emotion: dict[str, str] = {}
for _, row in dataset.iterrows():
    ar = str(row.get('enhanced_emotion_ar', '')).strip()
    en = str(row.get('enhanced_emotion_en', '')).strip()
    if ar and ar != 'nan' and ar not in _ar_en_emotion:
        _ar_en_emotion[ar] = en if en and en != 'nan' else ar


def emotion_en(emotion_ar: str) -> str:
    return _ar_en_emotion.get(emotion_ar, emotion_ar)


print(f"[Startup] {len(_ar_en_emotion)} unique enhanced_emotion_ar → en mappings")
# ---------------------------------------------------------------------------
# Build surah navigation map (surah_roman → ordered list of ayahs)
# Used to serve prev/next ayah for context navigation in the frontend.
# ---------------------------------------------------------------------------
_surah_nav: dict[str, list[dict]] = {}
for _surah, _group in dataset.groupby('surah_name_roman', sort=False):
    _surah_nav[str(_surah)] = _group[['ayah_ar', 'ayah_en']].to_dict('records')

print(f"[Startup] Navigation map: {len(_surah_nav)} surahs indexed")
print("[Startup] Ready.\n")

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Takwa — Arabic Emotion-Based Quran Recommender",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    text: str = Field(..., min_length=3, description="Texte arabe de l'utilisateur")


class ContextAyah(BaseModel):
    """Verset adjacent (avant ou après) pour la navigation contextuelle."""
    ayah_ar: str
    ayah_en: str


class AyahResult(BaseModel):
    surah_name_ar:      str
    surah_name_roman:   str
    ayah_ar:            str
    ayah_en:            str
    tafsir:             str
    enhanced_emotion_ar: str
    enhanced_emotion_en: str
    similarity_score:   float
    relevance_score:    float
    prev_ayah:          ContextAyah | None = None
    next_ayah:          ContextAyah | None = None


class PredictResponse(BaseModel):
    emotion_class:       str   # 'positive' ou 'negative'
    matched_emotion_ar:  str   # émotion la plus proche (ex: خوف)
    matched_emotion_en:  str
    ayahs:               list[AyahResult]
    top_n:               int


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_RESULTS   = 5
TOP_K_EMOTIONS = 5    # nombre d'émotions candidates pour le filtrage
SIM_WEIGHT    = 0.6   # poids pour la similarité embedding (query ↔ émotion)
SCORE_WEIGHT  = 0.4   # poids pour similarity_score de data.csv


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalise(series: pd.Series) -> pd.Series:
    """Normalise une série numérique dans [0, 1]."""
    s_min, s_max = series.min(), series.max()
    if s_max > s_min:
        return (series - s_min) / (s_max - s_min)
    return pd.Series(np.ones(len(series)), index=series.index)


def predict_class(text: str) -> tuple[str, str, np.ndarray]:
    """
    Niveau 1 — Classification binaire.

    Returns:
        (emotion_class, cleaned_text, query_vector_384D)
        emotion_class est toujours 'positive' ou 'negative'.
    """
    cleaned = preprocess(text)
    if not cleaned:
        raise HTTPException(
            status_code=422,
            detail="Texte non traitable. Veuillez saisir du texte en arabe."
        )

    # Classification TF-IDF
    X = vectorizer.transform([cleaned])
    predicted = classifier.predict(X)[0]

    # Embedding de la requête (utilisé pour le fallback et le niveau 2)
    query_vec = encode_text(cleaned)

    if predicted == 'neutral':
        # Fallback : choisir positive ou negative selon la max-similarité
        max_pos = cosine_similarity([query_vec], pos_embeddings).max()
        max_neg = cosine_similarity([query_vec], neg_embeddings).max()
        predicted = 'positive' if max_pos >= max_neg else 'negative'

    return predicted, cleaned, query_vec


def retrieve_ayahs(
    emotion_class: str,
    query_vec: np.ndarray,
    n: int = MAX_RESULTS,
) -> tuple[str, list[dict]]:
    """
    Niveau 2 — Similarité sémantique + filtrage data.csv.

    Returns:
        (matched_emotion_ar, list_of_ayah_dicts)
    """
    # --- Choisir liste et embeddings selon la classe ---
    if emotion_class == 'positive':
        emo_list, emo_vecs = positive_emotions, pos_embeddings
    else:
        emo_list, emo_vecs = negative_emotions, neg_embeddings

    # --- Similarité query ↔ émotions de la classe ---
    sims = cosine_similarity([query_vec], emo_vecs)[0]  # shape (K,)
    top_k_idx = np.argsort(sims)[-TOP_K_EMOTIONS:][::-1]
    top_emotions = [emo_list[i] for i in top_k_idx]
    top_emo_sims = {emo_list[i]: float(sims[i]) for i in top_k_idx}

    matched_emotion_ar = top_emotions[0]  # émotion la plus proche

    # --- Filtrage data.csv ---
    mask = (
        (dataset['emotion'] == emotion_class) &
        (dataset['enhanced_emotion_ar'].isin(top_emotions)) &
        (dataset['ayah_ar'].str.split().str.len() > 4)
    )
    matches = dataset[mask].copy()

    # Fallback si aucune correspondance sur les top-K émotions
    if matches.empty:
        fallback_mask = (
            (dataset['emotion'] == emotion_class) &
            (dataset['ayah_ar'].str.split().str.len() > 4)
        )
        matches = dataset[fallback_mask].copy()
        if matches.empty:
            return matched_emotion_ar, []
        # Trier uniquement par similarity_score
        matches = matches.sort_values('similarity_score', ascending=False)
        top = matches.head(n)
        return matched_emotion_ar, _build_results(top, top_emo_sims, matched_emotion_ar)

    # --- Score final ---
    matches['_emo_sim'] = matches['enhanced_emotion_ar'].map(top_emo_sims).fillna(0.0)

    sim_score_col = matches['similarity_score'].fillna(0.0)
    matches['_norm_score'] = _normalise(sim_score_col)

    matches['_final_score'] = (
        SIM_WEIGHT   * matches['_emo_sim'] +
        SCORE_WEIGHT * matches['_norm_score']
    )

    top = matches.nlargest(n, '_final_score')
    return matched_emotion_ar, _build_results(top, top_emo_sims, matched_emotion_ar)


def _get_context(surah_roman: str, ayah_ar: str) -> tuple[dict | None, dict | None]:
    """Return (prev_ayah, next_ayah) dicts for a given verse within its surah."""
    verses = _surah_nav.get(surah_roman, [])
    for i, v in enumerate(verses):
        if v['ayah_ar'] == ayah_ar:
            prev_v = verses[i - 1] if i > 0 else None
            next_v = verses[i + 1] if i < len(verses) - 1 else None
            return prev_v, next_v
    return None, None


def _build_results(
    top: pd.DataFrame,
    top_emo_sims: dict[str, float],
    matched_emotion_ar: str,
) -> list[dict]:
    results = []
    for _, row in top.iterrows():
        e_ar = str(row.get('enhanced_emotion_ar', '')).strip()
        if e_ar == 'nan':
            e_ar = matched_emotion_ar

        final = float(row.get('_final_score', row.get('similarity_score', 0.0)))

        surah_roman = str(row.get('surah_name_roman', ''))
        ayah_ar_text = str(row.get('ayah_ar', ''))
        prev_v, next_v = _get_context(surah_roman, ayah_ar_text)

        results.append({
            'surah_name_ar':       str(row.get('surah_name_ar', '')),
            'surah_name_roman':    surah_roman,
            'ayah_ar':             ayah_ar_text,   # JAMAIS modifié
            'ayah_en':             str(row.get('ayah_en', '')),
            'tafsir':              str(row.get('tafsir', '')),
            'enhanced_emotion_ar': e_ar,
            'enhanced_emotion_en': emotion_en(e_ar),
            'similarity_score':    float(row.get('similarity_score', 0.0)),
            'relevance_score':     round(final, 4),
            'prev_ayah':           prev_v,
            'next_ayah':           next_v,
        })
    return results


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get('/health')
def health():
    return {
        'status':           'ok',
        'model':            str(MODEL_PATH.name),
        'dataset_rows':     len(dataset),
        'positive_emotions': len(positive_emotions),
        'negative_emotions': len(negative_emotions),
    }


@app.get('/emotions')
def list_emotions():
    """Retourne les listes d'émotions positives et négatives."""
    return {
        'positive': [{'ar': e, 'en': emotion_en(e)} for e in positive_emotions],
        'negative': [{'ar': e, 'en': emotion_en(e)} for e in negative_emotions],
    }


@app.post('/predict', response_model=PredictResponse)
def predict(req: PredictRequest):
    """
    Pipeline principal :
      1. Prétraitement + classification binaire (positive / negative)
      2. Similarité sémantique avec enhanced_emotion_ar
      3. Filtrage + tri des versets
    """
    emotion_class, _cleaned, query_vec = predict_class(req.text)
    matched_ar, ayahs_raw = retrieve_ayahs(emotion_class, query_vec, n=MAX_RESULTS)

    return PredictResponse(
        emotion_class=emotion_class,
        matched_emotion_ar=matched_ar,
        matched_emotion_en=emotion_en(matched_ar),
        ayahs=[AyahResult(**a) for a in ayahs_raw],
        top_n=len(ayahs_raw),
    )
