"""Arabic-aware text normalisation helpers used for example selection."""

import re

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"
_WHITESPACE = re.compile(r"\s+")

_CHAR_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ئ": "ي",
        "ؤ": "و",
        "ة": "ه",
    }
)


def normalize_arabic(text: str) -> str:
    """Light Arabic normalisation: diacritics, tatweel, letter variants."""
    text = _DIACRITICS.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = text.translate(_CHAR_MAP)
    return _WHITESPACE.sub(" ", text).strip().lower()


def tokenize(text: str) -> set[str]:
    normalized = normalize_arabic(text)
    return {token for token in normalized.split(" ") if token}


def jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)
