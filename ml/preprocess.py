"""
Arabic NLP Preprocessing Pipeline
===================================
Handles normalization, diacritic removal, and cleaning of Arabic text.
Preprocessing is applied ONLY to training features and user input —
Quranic text (ayah_ar) is never modified.
"""

import re


# ---------------------------------------------------------------------------
# Arabic Unicode ranges & patterns
# ---------------------------------------------------------------------------

# Diacritics (tashkil): harakat + shadda + sukun + maddah + etc.
ARABIC_DIACRITICS = re.compile(r'[\u0610-\u061A\u064B-\u065F\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED]')

# Tatweel (kashida) — elongation character
TATWEEL = re.compile(r'\u0640')

# Keep only Arabic letters, spaces, and common punctuation; strip everything else
ARABIC_LETTERS_ONLY = re.compile(r'[^\u0600-\u06FF\s]')

# Multiple whitespace → single space
MULTI_SPACE = re.compile(r'\s+')


# ---------------------------------------------------------------------------
# Letter normalization mappings
# ---------------------------------------------------------------------------

NORMALIZATION_MAP = {
    # Alef variants → bare alef
    '\u0622': '\u0627',  # آ → ا
    '\u0623': '\u0627',  # أ → ا
    '\u0625': '\u0627',  # إ → ا
    '\u0671': '\u0627',  # ٱ (wasla) → ا
    # Ya variants → dotless ya
    '\u0649': '\u064A',  # ى → ي
    # Ta marbuta → ha
    '\u0629': '\u0647',  # ة → ه
    # Waw with hamza → waw
    '\u0624': '\u0648',  # ؤ → و
    # Ya with hamza → ya
    '\u0626': '\u064A',  # ئ → ي
}


def normalize_arabic(text: str) -> str:
    """Apply letter-level normalization to Arabic text."""
    for src, tgt in NORMALIZATION_MAP.items():
        text = text.replace(src, tgt)
    return text


def remove_diacritics(text: str) -> str:
    """Remove all tashkil (diacritical marks) from Arabic text."""
    return ARABIC_DIACRITICS.sub('', text)


def remove_tatweel(text: str) -> str:
    """Remove Arabic tatweel (kashida elongation character)."""
    return TATWEEL.sub('', text)


def keep_arabic_only(text: str) -> str:
    """Strip non-Arabic characters (Latin, digits, punctuation, etc.)."""
    return ARABIC_LETTERS_ONLY.sub(' ', text)


def clean_whitespace(text: str) -> str:
    """Collapse repeated whitespace and strip leading/trailing spaces."""
    return MULTI_SPACE.sub(' ', text).strip()


def preprocess(text: str) -> str:
    """
    Full Arabic preprocessing pipeline (applied to tafsir / user input only).

    Steps:
    1. Remove diacritics
    2. Remove tatweel
    3. Normalize Arabic letters
    4. Keep Arabic characters only
    5. Collapse whitespace
    """
    if not isinstance(text, str) or not text.strip():
        return ''
    text = remove_diacritics(text)
    text = remove_tatweel(text)
    text = normalize_arabic(text)
    text = keep_arabic_only(text)
    text = clean_whitespace(text)
    return text
