import numpy as np
import pytest

from ar_wordsearch.recognition.reader import Candidate, CellReading
from ar_wordsearch.recognition.word_report import report, search


def cell(chars, confidence=0.1):
    return CellReading(tuple(Candidate(c, 0.8 - i * 0.04) for i, c in enumerate(chars)), confidence)


def test_tolerant_details_and_no_mutation(capsys):
    grid = np.array([[cell("XK"), cell("E"), cell("MPR"), cell("N"), cell("E"), cell("L")]])
    result = report(grid, ["KERNEL"], "Synthetic test")[0]
    assert result.status == "UNCERTAIN"
    assert result.hits[0].substitutions == (0, 2)
    assert "".join(c.char for c in grid.flat) == "XEMNEL"
    output = capsys.readouterr().out
    assert "rank=2" in output and "rank=3" in output and "substitutions=2" in output


@pytest.mark.parametrize("first", [cell("XK", 0.30), cell("XK", 0.9), cell("XYZ"), CellReading()])
def test_not_found(first):
    grid = np.array([[first, cell("E"), cell("Y")]])
    assert search(grid, "KEY").status == "NOT_FOUND"


def test_reject_three_changes():
    grid = np.array([[cell("XK"), cell("ZE"), cell("VY")]])
    assert search(grid, "KEY").status == "NOT_FOUND"


def test_exact_wins_and_palindromes():
    grid = np.array([[cell("XK"), cell("E"), cell("Y")], [cell("K"), cell("E"), cell("Y")]])
    result = search(grid, "KEY")
    assert result.status == "EXACT" and len(result.hits) == 1
    assert search(grid[:1], "KEY").status == "UNCERTAIN"
    assert len(search(np.array([[cell(c) for c in "LEVELLEVEL"]]), "LEVEL").hits) == 2
