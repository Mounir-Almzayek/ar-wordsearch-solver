"""The B1 reader with the same scores, computed only for templates that can still win."""

import numpy as np

from ar_wordsearch.alphabet import ARABIC
from ar_wordsearch.recognition.arabic.reader import ArabicReader, _describe, _dot_products
from ar_wordsearch.recognition.reader import Candidate, CellReading


class FastArabicReader(ArabicReader):
    """Same letters and scores as the B1 reader.

    The dots add at most 0 to a score and the whole glyph at most 0.42. So the body score alone
    already excludes most templates, and the slow comparison of the dots runs on the others.
    """

    def __init__(self, *args, **options) -> None:
        super().__init__(*args, **options)
        self._letter = np.empty(len(self.labels), int)
        for index, members in enumerate(self.indices):
            self._letter[members] = index
        self._dot_sums = self.dots.sum(axis=1)

    def read_cell(self, image: np.ndarray) -> CellReading:
        glyph = _describe(image)
        if glyph is None:
            return CellReading()
        body = _dot_products(glyph.body[None], self.bodies)[0] - 0.08 * np.abs(
            np.log(self.aspects / glyph.aspect)
        )
        eligible = body >= max(0.25, float(body.max()) - 0.42)
        penalty = 0.12 * np.minimum(3, np.abs(self.groups - glyph.groups)) + 0.07 * np.minimum(
            3, np.abs(self.positions - glyph.position).sum(axis=1)
        )
        scores = 0.58 * body + 0.42 * _dot_products(glyph.whole[None], self.whole)[0] - penalty
        scores[~eligible] = -2
        # Upper bounds. A template more than 0.12 below the third letter cannot reach the top.
        bounds = np.full(len(ARABIC), -2.0)
        np.maximum.at(bounds, self._letter, scores)
        rows = np.flatnonzero(eligible & (scores >= np.sort(bounds)[-3] - 0.12))
        dot = glyph.dots.reshape(-1)
        error = np.abs(self.dots[rows] - dot).sum(axis=1)
        exact = np.full(len(ARABIC), -2.0)
        scores[rows] -= 0.12 * error / np.maximum(self._dot_sums[rows] + dot.sum(), 1)
        np.maximum.at(exact, self._letter[rows], scores[rows])
        order = np.argsort(-exact, kind="stable")[:3]
        first, second = exact[order[:2]]
        if first < 0.32:
            return CellReading()
        confidence = float(np.clip(first * min(1.0, (first - second) / 0.10), 0, 1))
        return CellReading(tuple(Candidate(ARABIC[i], float(exact[i])) for i in order), confidence)
