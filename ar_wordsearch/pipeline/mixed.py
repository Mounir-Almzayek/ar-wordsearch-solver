"""Pages that mix English letters, Arabic letters and digits.

Some glyphs look the same in several scripts: alef, I and 1, or heh, O and 0. A cell therefore
keeps the best candidates of every script, and each word is searched in its own script only.
"""

from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.alphabet import (
    ARABIC_DIGITS,
    DIGITS,
    ENGLISH,
    SCRIPT_OF,
    SCRIPTS,
    normalize_word,
)
from ar_wordsearch.recognition.arabic.templates import FAMILIES
from ar_wordsearch.recognition.reader import (
    FONTS,
    ROOT,
    Candidate,
    Cell,
    CellReading,
    Settings,
    extract,
)
from ar_wordsearch.search.solver import WordResult, solve

from .fast_arabic import FastArabicReader
from .fast_reader import FastReader, _normalized
from .page import sharpen_letters

ARABIC_FONTS = (*FAMILIES, "DejaVuSans", "NotoSansArabic")
ARABIC_DIGIT_FONTS = ("DejaVuSans", "Amiri", "NotoNaskhArabic")
CLEAR_MARGIN = 0.15  # as in the T3 reader
# How far the script of a word may be behind the best script of a cell. Measured on simulated
# camera views: 0.25 keeps all cells of the right script and about 40% of the wrong ones.
MAX_BEHIND = 0.25
MAX_HIT_BEHIND = 0.1  # mean over the letters of a word
WORSE_HIT = 0.03  # a second place of the same word must fit its scripts about as well
MIN_SCORE = 0.42
CLEAR_FOREIGN = 0.55  # score of a glyph from another alphabet than the one of the page
ZERO = ARABIC_DIGITS[0]


def _confidence(candidates: Sequence[Candidate]) -> float:
    first = candidates[0].score
    gap = first - candidates[1].score if len(candidates) > 1 else CLEAR_MARGIN
    return float(np.clip(first * min(1.0, gap / CLEAR_MARGIN), 0, 1))


def best_per_script(ranked: Iterable[Candidate], count: int = 3) -> tuple[Candidate, ...]:
    """Keep the first candidates of every script, without changing their order."""
    seen: Counter[str] = Counter()
    kept = []
    for candidate in ranked:
        script = SCRIPT_OF[candidate.char]
        seen[script] += 1
        if seen[script] <= count:
            kept.append(candidate)
    return tuple(kept)


def in_scripts(cell: CellReading, scripts: Sequence[str]) -> CellReading:
    """The same cell as it reads in some scripts, or an empty reading."""
    if not isinstance(cell, CellReading) or not cell.valid:
        return cell
    kept = [c for c in cell.candidates if SCRIPT_OF[c.char] in scripts]
    if len(kept) == len(cell.candidates):
        return cell
    if not kept or kept[0].score < cell.candidates[0].score - MAX_BEHIND:
        return CellReading()
    return CellReading(tuple(kept[:3]), _confidence(kept))


def _behind(cell: CellReading, scripts: Sequence[str]) -> float:
    """Distance from the best script of a cell to the best one of these scripts."""
    if not isinstance(cell, CellReading) or not cell.valid:
        return 0.0
    own = [c.score for c in cell.candidates if SCRIPT_OF[c.char] in scripts]
    return cell.candidates[0].score - max(own, default=-1.0)


def _fitting(readings: Sequence, scripts: Sequence[str], result: WordResult) -> WordResult:
    """Drop places where a word only fits because look-alikes of other scripts are allowed."""
    if not result.hits:
        return result
    costs = [np.mean([_behind(readings[r][c], scripts) for r, c in h.path]) for h in result.hits]
    limit = min(MAX_HIT_BEHIND, min(costs) + WORSE_HIT)
    hits = tuple(hit for hit, cost in zip(result.hits, costs) if cost <= limit)
    return WordResult(result.word, result.status if hits else "NOT_FOUND", hits)


def _alternatives(word: str) -> list[tuple[str, tuple[str, ...]]]:
    """Ways to print a word, with their scripts. Numbers may use either kind of digits."""
    ways = [word]
    for source, target in ((DIGITS, ARABIC_DIGITS), (ARABIC_DIGITS, DIGITS)):
        other = word.translate(str.maketrans(source, target))
        if other != word:
            ways.append(other)
    return [(way, tuple(sorted({SCRIPT_OF[char] for char in way}))) for way in ways]


def solve_words(
    readings: Sequence, words: Iterable[str], *, low_confidence: float | None = None
) -> tuple[WordResult, ...]:
    """The T3 search, with every word limited to the scripts that it is written in."""
    views: dict[tuple[str, ...], list] = {}
    results = []
    for value in words:
        word = normalize_word(value)
        best = None
        for way, scripts in _alternatives(word):
            if scripts not in views:
                views[scripts] = [[in_scripts(cell, scripts) for cell in row] for row in readings]
            found = solve(views[scripts], [way], low_confidence=low_confidence)[0]
            found = _fitting(readings, scripts, found)
            if best is None or (best.status != "EXACT" and found.hits):
                best = found
            if best.status == "EXACT":
                break
        results.append(WordResult(word, best.status, best.hits))
    return tuple(results)


class MixedReader:
    """Reads every cell with the T3 templates, digit templates and the Arabic reader."""

    def __init__(self, root: Path = ROOT, config: Settings = Settings()) -> None:
        self.config = config
        files = [(char, root / font / f"{char}.png") for font in FONTS for char in ENGLISH]
        files += [
            (char, root / "digits" / font / f"{char}.png") for font in FONTS for char in DIGITS
        ]
        files += [
            (char, root / "digits_arabic" / font / f"{char}.png")
            for font in ARABIC_DIGIT_FONTS
            for char in ARABIC_DIGITS
            if char != ZERO  # only a dot, see _zero
        ]
        glyphs = []
        for char, path in files:
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            glyph = None if image is None else extract(image, config)
            if glyph is None:
                raise ValueError(f"Bad template {path}")
            glyphs.append(glyph)
        self.chars = np.array([char for char, _ in files])
        self.names = tuple(dict.fromkeys(self.chars.tolist()))
        self.members = [np.flatnonzero(self.chars == name) for name in self.names]
        self.aspects = np.array([g.aspect for g in glyphs])
        self.stems = np.array([g.stem for g in glyphs])
        self.holes = np.array([g.holes for g in glyphs])
        self._rows = _normalized(np.stack([g.mask for g in glyphs]))
        self.arabic = FastArabicReader(families=ARABIC_FONTS)

    # The products of the fast reader only need config and _rows.
    _fixed_scores = FastReader._fixed_scores
    _match_scores = FastReader._match_scores

    def _latin(self, image: np.ndarray) -> list[Candidate]:
        glyph = extract(image, self.config)
        if glyph is None:
            return []
        scores = self._match_scores(glyph.mask)
        scores -= self.config.stem_penalty * np.abs(self.stems - glyph.stem)
        scores -= self.config.hole_penalty * np.abs(self.holes - glyph.holes)
        scores -= self.config.aspect_penalty * np.abs(self.aspects - glyph.aspect)
        best = [float(scores[ids].max()) for ids in self.members]
        return [Candidate(char, score) for char, score in zip(self.names, best)]

    @staticmethod
    def _zero(image: np.ndarray) -> list[Candidate]:
        """The Arabic zero is a small compact dot in the middle of an otherwise empty cell."""
        if np.ptp(image) < 20:
            return []
        ink = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
        count, _, stats, _ = cv2.connectedComponentsWithStats(ink)
        side = min(image.shape)
        parts = [s for s in stats[1:count] if s[4] >= 0.002 * side * side]
        if len(parts) != 1:
            return []
        x, y, w, h, area = parts[0]
        middle = np.hypot(x + w / 2 - image.shape[1] / 2, y + h / 2 - image.shape[0] / 2)
        compact = 0.06 * side <= min(w, h) and max(w, h) <= 0.22 * side and area >= 0.45 * w * h
        return [Candidate(ZERO, 0.8)] if compact and middle <= 0.25 * side else []

    def read_cell(self, image: np.ndarray, sharp: np.ndarray | None = None) -> CellReading:
        found = self._latin(image if sharp is None else sharp)
        found += self.arabic.read_cell(image).candidates
        found += self._zero(image)
        ranked = best_per_script(sorted(found, key=lambda c: -c.score))
        if not ranked or ranked[0].score < MIN_SCORE:
            return CellReading()
        return CellReading(ranked, _confidence(ranked))

    def read_foreign(self, image: np.ndarray, language: str) -> CellReading:
        """A clear glyph of another script than the one of the page, or an empty reading."""
        cell = self.read_cell(image)
        clear = cell.valid and cell.candidates[0].score >= CLEAR_FOREIGN
        return cell if clear and SCRIPT_OF[cell.char] != language else CellReading()

    def read(
        self, grid: np.ndarray, cells: list[Cell], occluded: np.ndarray | None = None
    ) -> np.ndarray:
        """Object matrix of readings, like the T3 reader."""
        shape = max(c.row for c in cells) + 1, max(c.col for c in cells) + 1
        readings = np.full(shape, None, dtype=object)
        sharp = sharpen_letters(grid, cells[0].bounds_g[2] - cells[0].bounds_g[0])
        for c in cells:
            x, y, right, bottom = c.bounds_g
            part = np.s_[y:bottom, x:right]
            hidden = occluded is not None and occluded[part].any()
            readings[c.row, c.col] = (
                CellReading() if hidden else self.read_cell(grid[part], sharp[part])
            )
        return readings


__all__ = ["MixedReader", "SCRIPTS", "best_per_script", "in_scripts", "solve_words"]
