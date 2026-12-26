"""Supported isolated glyphs for English and Arabic word-search puzzles."""

from collections.abc import Iterable
from string import ascii_uppercase

ENGLISH = ascii_uppercase
ARABIC = "\u0627\u0628\u062a\u062b\u062c\u062d\u062e\u062f\u0630\u0631\u0632\u0633\u0634\u0635\u0636\u0637\u0638\u0639\u063a\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u0648\u064a"
LETTERS = ENGLISH + ARABIC


def normalize_word(value: str) -> str:
    if value and value.isascii() and value.isalpha():
        return value.upper()
    if value and all(c in ARABIC for c in value):
        return value
    raise ValueError(f"Expected base English or Arabic letters, got {value!r}")


def word_language(words: Iterable[str]) -> str:
    languages = {"ar" if normalize_word(w)[0] in ARABIC else "en" for w in words}
    if len(languages) != 1:
        raise ValueError("Use one alphabet per puzzle")
    return languages.pop()
