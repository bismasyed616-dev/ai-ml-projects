import re
import unicodedata


def strip_diacritics(s: str) -> str:
    """ă/â/î/ș/ț -> a/a/i/s/t, so queries typed without diacritics still match (very common in Romanian)."""
    s = s.replace("ş", "ș").replace("ţ", "ț")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def tokenize(s: str):
    return re.findall(r"[a-z0-9]+", strip_diacritics(s.lower()))


def split_sentences(s: str):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-ZĂÂÎȘȚ])", s) if x.strip()]


def norm_answer(s: str) -> str:
    return re.sub(r"[\s.,]", "", s.lower())
