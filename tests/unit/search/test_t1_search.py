import json
import sys
from types import SimpleNamespace

import pytest

from ar_wordsearch.search.solver import DIRECTIONS, load_words, solve
from scripts.t1 import t1_search


@pytest.mark.parametrize("dr,dc", DIRECTIONS)
def test_eight_directions(dr, dc):
    grid = [list("XXX") for _ in range(3)]
    grid[1 - dr][1 - dc] = "A"
    grid[1][1] = "B"
    grid[1 + dr][1 + dc] = "C"
    (result,) = solve(grid, ["abc"])
    (hit,) = result.hits
    assert hit.direction == (dr, dc)
    assert hit.start == (1 - dr, 1 - dc)
    assert hit.path == (hit.start, (1, 1), (1 + dr, 1 + dc))
    assert hit.score is None and hit.status == "EXACT"


def test_intersections_palindromes_duplicates_and_edges():
    a, b, c, d, e = solve(["ABA?", "XOX?", "ABA?"], ["ABA", "BOB", "ABA", "AAX", "B"])
    assert a == c and len(a.hits) == 2
    assert len(b.hits) == 1
    assert b.hits[0].path == ((0, 1), (1, 1), (2, 1))
    assert d.status == "NOT_FOUND" and not d.hits
    assert len(e.hits) == 2
    assert not solve(["A?A"], ["AAA"])[0].hits


def reading(letters, confidence):
    return SimpleNamespace(
        valid=True,
        confidence=confidence,
        candidates=[
            SimpleNamespace(char=letter, score=1.0 - 0.1 * i) for i, letter in enumerate(letters)
        ],
    )


def test_uncertain_requires_rank_confidence_and_no_exact_match():
    grid = [[reading("CQ", 0.9), reading("XOAB", 0.1), reading("ZT", 0.1)]]
    assert solve(grid, ["CAT"])[0].status == "NOT_FOUND"
    result, high, fourth = solve(grid, ["CAT", "QXT", "CBT"], low_confidence=0.5)
    assert result.status == "UNCERTAIN" and result.hits[0].substitutions == (1, 2)
    assert result.hits[0].score == pytest.approx(0.9)
    assert high.status == fourth.status == "NOT_FOUND"
    assert not solve(grid, ["CAT"], low_confidence=0.5, max_substitutions=1)[0].hits
    (exact,) = solve([*grid, "CAT"], ["CAT"], low_confidence=0.5)
    assert exact.status == "EXACT" and len(exact.hits) == 1


def test_loading_and_invalid_inputs(tmp_path):
    path = tmp_path / "words.txt"
    path.write_text("one\n\ntwo \nONE\nFOUR\nFIVE\n", encoding="utf-8-sig")
    assert load_words(path) == ("ONE", "TWO", "ONE", "FOUR", "FIVE")
    path.write_text("test")
    with pytest.raises(ValueError):
        load_words(path)
    for grid in [[], [""], ["X", "YY"], ["A9"]]:
        with pytest.raises(ValueError):
            solve(grid, ["AAA"])


def test_manual_search_cli(tmp_path, monkeypatch, capsys):
    grid = tmp_path / "grid.txt"
    grid.write_text("A B C\nD E F\nG H I")
    words = tmp_path / "words.txt"
    words.write_text("abc\nGEC\nDEF\nCFI\nIJK")
    monkeypatch.setattr(sys, "argv", ["t1_search", str(grid), "--words", str(words)])
    t1_search.main()
    output = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert output[1]["hits"][0]["start"] == [2, 0]
    assert output[-1]["status"] == "NOT_FOUND"
