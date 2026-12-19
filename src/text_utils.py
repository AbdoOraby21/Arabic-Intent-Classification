"""Shared Arabic text helpers (single implementation used by split/retrieval)."""
import re

_DIACRITICS = re.compile("[\u064B-\u0652\u0640]")
_PUNCT = re.compile(r"[^\w\s]")


def normalize(text: str) -> str:
    """Strip diacritics/tatweel/punctuation and unify alef/ya/ta-marbuta."""
    text = _DIACRITICS.sub("", str(text))
    text = re.sub("[إأآ]", "ا", text).replace("ى", "ي").replace("ة", "ه")
    text = _PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()
