"""Regression: missing cells are not positive identity evidence."""

import numpy as np

from ar_wordsearch.pipeline.stages import same_letters
from ar_wordsearch.recognition.reader import Candidate, CellReading


def test_unknown_cells_cannot_confirm_identity():
    first = np.full((8, 8), CellReading(), dtype=object)
    second = first.copy()
    assert not same_letters(first, second)
    first[:2] = CellReading((Candidate("A", 0.9),), 0.9)
    second[:2] = first[:2]
    assert not same_letters(first, second)
    first[:] = CellReading((Candidate("A", 0.9),), 0.9)
    second[:] = first
    assert same_letters(first, second)
