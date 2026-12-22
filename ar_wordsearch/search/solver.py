"""Straight-line word search. Local types only, pending team contract review."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Literal, Protocol

Point = tuple[int, int]
DIRECTIONS = tuple((r, c) for r in (-1, 0, 1) for c in (-1, 0, 1) if r or c)


class Candidate(Protocol):
    """A ranked letter from the reader."""

    char: str
    score: float


class Reading(Protocol):
    """Structural input from recognition. Confidence uses the reader's own scale."""

    valid: bool
    confidence: float
    candidates: Sequence[Candidate]


@dataclass(frozen=True)
class WordHit:
    """Ordered (row, col) cells and zero-based indices of any substitutions."""

    word: str
    path: tuple[Point, ...]
    direction: Point
    substitutions: tuple[int, ...]
    score: float | None
    status: Literal["EXACT", "UNCERTAIN"]

    @property
    def start(self) -> Point:
        return self.path[0]


@dataclass(frozen=True)
class WordResult:
    """One result per input word, including repeats."""

    word: str
    status: Literal["EXACT", "UNCERTAIN", "NOT_FOUND"]
    hits: tuple[WordHit, ...]


def _letters(value: str) -> str:
    if not value.isascii() or not value.isalpha():
        raise ValueError(f"Expected English letters, got {value!r}")
    return value.upper()


def load_words(path: str | Path) -> tuple[str, ...]:
    """Read 5–10 words, preserving order and duplicates. Ignore blank lines."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    words = tuple(_letters(line.strip()) for line in lines if line.strip())
    if not 5 <= len(words) <= 10:
        raise ValueError("Expected 5 to 10 words in the file")
    return words


def _choices(cell: str | Reading, cutoff: float | None) -> dict[str, float | None]:
    if isinstance(cell, str):
        if len(cell) != 1:
            raise ValueError("Expected one letter per cell")
        return {} if cell == "?" else {_letters(cell): None}
    if not cell.valid:
        return {}
    if not cell.candidates or not isfinite(cell.confidence):
        raise ValueError("Valid readings need ranked candidates and finite confidence")
    limit = 3 if cutoff is not None and cell.confidence < cutoff else 1
    choices: dict[str, float | None] = {}
    for candidate in cell.candidates[:limit]:
        letter = _letters(candidate.char)
        if len(letter) != 1 or letter in choices or not isfinite(candidate.score):
            raise ValueError("Expected distinct letters with finite scores")
        choices[letter] = candidate.score
    return choices


def _hits(grid: list[list[dict[str, float | None]]], word: str, limit: int) -> tuple[WordHit, ...]:
    rows, cols = len(grid), len(grid[0])
    hits = []
    palindrome = word == word[::-1]
    for r in range(rows):
        for c in range(cols):
            if word[0] not in grid[r][c]:
                continue
            for dr, dc in DIRECTIONS:
                end = r + dr * (len(word) - 1), c + dc * (len(word) - 1)
                if not (0 <= end[0] < rows and 0 <= end[1] < cols):
                    continue
                if palindrome and end < (r, c):
                    continue
                path = []
                substitutions = []
                scores = []
                for i, letter in enumerate(word):
                    y, x = r + i * dr, c + i * dc
                    choices = grid[y][x]
                    if letter not in choices:
                        break
                    if letter != next(iter(choices)):
                        substitutions.append(i)
                        if len(substitutions) > limit:
                            break
                    path.append((y, x))
                    score = choices[letter]
                    if score is not None:
                        scores.append(score)
                else:
                    mean = sum(scores) / len(word) if len(scores) == len(word) else None
                    hits.append(
                        WordHit(
                            word,
                            tuple(path),
                            (dr, dc),
                            tuple(substitutions),
                            mean,
                            "UNCERTAIN" if substitutions else "EXACT",
                        )
                    )
                if len(word) == 1:
                    break
    return tuple(hits)


def solve(
    readings: Sequence[Sequence[str | Reading]],
    words: Iterable[str],
    *,
    low_confidence: float | None = None,
    max_substitutions: int = 2,
) -> tuple[WordResult, ...]:
    """Exact first. Enable alternatives only with an explicit reader-specific cutoff."""
    if max_substitutions not in (0, 1, 2) or (
        low_confidence is not None and not isfinite(low_confidence)
    ):
        raise ValueError("Expected 0–2 substitutions and a finite cutoff")
    grid = [[_choices(cell, low_confidence) for cell in row] for row in readings]
    if not grid or not grid[0] or any(len(row) != len(grid[0]) for row in grid):
        raise ValueError("Expected a nonempty rectangular grid")
    results = []
    for value in words:
        word = _letters(value)
        hits = _hits(grid, word, 0)
        if not hits and low_confidence is not None and max_substitutions:
            hits = _hits(grid, word, max_substitutions)
        results.append(WordResult(word, hits[0].status if hits else "NOT_FOUND", hits))
    return tuple(results)
