"""Exercise orientation and exact word search on a non-square raster."""

import numpy as np
import pytest

from ar_wordsearch.recognition.evaluate import sample
from ar_wordsearch.recognition.orientation_report import evaluate_grid
from ar_wordsearch.recognition.reader import Reader


@pytest.mark.parametrize("turn", range(4))
def test_real_search_rotation(turn):
    grid = np.vstack([np.hstack([sample(c) for c in row]) for row in ("ABC", "KXY")])
    ranked = evaluate_grid(Reader(), np.rot90(grid, turn), 64, ["ABC", "KXY", "ABC"])
    assert ranked[0].turns_ccw == (-turn) % 4
    assert ranked[0].word_count == 2
    assert ranked[1].word_count < 2
    assert "".join(c.char for c in ranked[0].readings.flat) == "ABCKXY"
