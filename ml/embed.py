"""
Embedding Module — Sentence-Transformers (Arabic-compatible)
=============================================================
Loads paraphrase-multilingual-MiniLM-L12-v2 once as a singleton.
Provides encode_text() and encode_batch() for the prediction pipeline.

The model is downloaded automatically on first use (~500 MB).
"""

import numpy as np
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Singleton model — loaded once at import time
# ---------------------------------------------------------------------------
_MODEL_NAME = 'paraphrase-multilingual-MiniLM-L12-v2'
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print(f"[Embed] Loading sentence-transformer model: {_MODEL_NAME} ...")
        _model = SentenceTransformer(_MODEL_NAME)
        print("[Embed] Model loaded.")
    return _model


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def encode_text(text: str) -> np.ndarray:
    """
    Encode a single Arabic string into a 384-dimensional vector.

    Args:
        text: Raw or preprocessed Arabic text.

    Returns:
        numpy array of shape (384,)
    """
    model = _get_model()
    return model.encode(text, convert_to_numpy=True, normalize_embeddings=True)


def encode_batch(texts: list[str]) -> np.ndarray:
    """
    Encode a list of strings into a matrix of embeddings.

    Args:
        texts: List of Arabic strings.

    Returns:
        numpy array of shape (N, 384)
    """
    model = _get_model()
    return model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
