"""Supported isolated glyphs for word-search puzzles: English, Arabic and digits."""

from collections.abc import Iterable
from string import ascii_uppercase, digits

ENGLISH = ascii_uppercase
ARABIC = "\u0627\u0628\u062a\u062b\u062c\u062d\u062e\u062f\u0630\u0631\u0632\u0633\u0634\u0635\u0636\u0637\u0638\u0639\u063a\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u0648\u064a"
DIGITS = digits
ARABIC_DIGITS = "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"
LETTERS = ENGLISH + ARABIC + DIGITS + ARABIC_DIGITS
SCRIPTS = {"en": ENGLISH, "ar": ARABIC, "digit": DIGITS, "arabic_digit": ARABIC_DIGITS}
SCRIPT_OF = {char: name for name, chars in SCRIPTS.items() for char in chars}
# Printed forms that are read as one of the 28 base letters.
_BASE = str.maketrans(
    "\u0623\u0625\u0622\u0671\u0649\u0626\u0624\u0629",
    "\u0627\u0627\u0627\u0627\u064a\u064a\u0648\u0647",
)


def normalize_word(value: str) -> str:
    word = value.upper().translate(_BASE) if value else ""
    if word and all(char in SCRIPT_OF for char in word):
        return word
    raise ValueError(f"Expected English or Arabic letters or digits, got {value!r}")


def word_scripts(words: Iterable[str]) -> set[str]:
    return {SCRIPT_OF[char] for word in words for char in normalize_word(word)}


def word_language(words: Iterable[str]) -> str:
    """Return "en" or "ar" for a puzzle with one alphabet, else "mixed"."""
    scripts = word_scripts(words)
    return scripts.pop() if scripts in ({"en"}, {"ar"}) else "mixed"
