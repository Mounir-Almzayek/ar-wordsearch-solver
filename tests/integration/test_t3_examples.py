"""Check T3 readings and word paths against independent manual transcriptions."""

import json
from pathlib import Path

import pytest

from ar_wordsearch.recognition.reader import Reader, Settings
from ar_wordsearch.recognition.word_report import load_words, read_example, report, search

ROOT = Path(__file__).resolve().parents[2]
CASES = json.loads((ROOT / "tests/fixtures/t3_annotations.json").read_text(encoding="utf-8"))


def reference_contains(labels, word):
    # Independent check using rows, columns and diagonals of the annotation.
    lines = list(labels) + ["".join(col) for col in zip(*labels)]
    for rows in (labels, labels[::-1]):
        for offset in range(1 - len(rows), len(rows[0])):
            lines.append(
                "".join(row[i + offset] for i, row in enumerate(rows) if 0 <= i + offset < len(row))
            )
    return any(word in line or word[::-1] in line for line in lines)


@pytest.mark.parametrize("case", CASES, ids=[c["image"] for c in CASES])
def test_examples(case):
    labels = case["labels"]
    assert all(len(line) == len(labels[0]) for line in labels)
    grid = read_example(case, Reader())
    results = report(grid, load_words(), case["image"] + "  |  TWO-STAGE")
    truth = "".join(labels)
    correct = sum(ch == r.char for ch, r in zip(truth, grid.flat))
    top3 = sum(any(c.char == ch for c in r.candidates) for ch, r in zip(truth, grid.flat))
    print(
        f"Letters {correct}/{grid.size} ({correct / grid.size:.2%})    Top 3 {top3 / grid.size:.2%}"
    )
    assert correct / grid.size >= 0.95 and top3 / grid.size >= 0.98
    for ch, r in zip(truth, grid.flat):
        if ch == "K":
            assert r.char == ch, r.candidates
    for result in results:
        assert bool(result.hits) == reference_contains(labels, result.word), result
        for hit in result.hits:
            assert "".join(labels[i][j] for i, j in hit.path) == result.word


@pytest.mark.parametrize("case", CASES, ids=[c["image"] for c in CASES])
def test_original_word_paths(case):
    labels = case["labels"]
    grid = read_example(case, Reader(config=Settings(max_shift=0)))
    for word in load_words():
        result = search(grid, word)
        assert bool(result.hits) == reference_contains(labels, word), result
        for hit in result.hits:
            assert "".join(labels[i][j] for i, j in hit.path) == word
            assert hit.substitutions == tuple(
                k for k, p in enumerate(hit.path) if grid[p].char != word[k]
            )
