from dataclasses import dataclass
from string import ascii_uppercase

import cv2
import numpy as np
import pytest

from ar_wordsearch.recognition.evaluate import evaluate, sample
from ar_wordsearch.recognition.orientation import rank_orientations
from ar_wordsearch.recognition.reader import FONTS, ROOT, Reader, Settings, extract


@dataclass
class Region:
    row: int
    col: int
    bounds_g: tuple[int, int, int, int]


@pytest.fixture(scope="module")
def reader():
    return Reader()


def test_templates(reader):
    for font in FONTS:
        for char in ascii_uppercase:
            raw = np.frombuffer((ROOT / font / f"{char}.png").read_bytes(), np.uint8)
            result = reader.read_cell(cv2.imdecode(raw, 0))
            assert result.char == char
            assert len({c.char for c in result.candidates}) == 3
            assert 0 <= result.confidence <= 1
            assert list(result.candidates) == sorted(result.candidates, key=lambda c: -c.score)


def test_invalid(reader):
    for value in (0, 255):
        assert not reader.read_cell(np.full((32, 32), value, np.uint8)).valid
    with pytest.raises(ValueError):
        reader.read_cell(np.zeros((12, 12)))
    assert not reader.read_cell(np.hstack([sample("A"), sample("B")])).valid


def test_features(reader):
    assert extract(sample("B")).holes == 2
    assert extract(sample("O")).holes == 1
    assert extract(sample("K")).stem > extract(sample("X")).stem
    matrix, accuracy, top3 = evaluate(reader, [(c, sample(c)) for c in ascii_uppercase])
    assert matrix.sum() == 26
    assert top3 >= accuracy >= 0.90


def test_rotations(reader):
    grid = np.vstack([np.hstack([sample(c) for c in row]) for row in ("ABC", "KXY")])
    cells = [
        Region(i, j, (64 * j, 64 * i, 64 * j + 64, 64 * i + 64)) for i in range(2) for j in range(3)
    ]
    mask = np.zeros_like(grid, dtype=bool)
    mask[0, 0] = True
    original = grid.copy()
    ranked = rank_orientations(
        reader,
        cv2.cvtColor(grid, cv2.COLOR_GRAY2BGR),
        cells,
        lambda a: int(a.shape == (3, 2)),
        mask,
    )
    assert ranked[0].word_count == 1
    assert sorted(r.turns_ccw for r in ranked) == [0, 1, 2, 3]
    for r in ranked:
        k = r.turns_ccw
        assert r.readings.shape == np.rot90(np.empty((2, 3)), k).shape
        assert np.rot90(r.readings, -k)[0, 0].char is None
        x, y, _ = r.transform @ [10, 20, 1]
        point = np.zeros_like(grid)
        point[20, 10] = 1
        assert np.rot90(point, k)[int(y), int(x)] == 1
        if k == 0:
            assert [v.char for v in r.readings.flat] == [None, "B", "C", "K", "X", "Y"]
    assert np.array_equal(grid, original)
    with pytest.raises(ValueError):
        reader.read(grid, cells[:-1])


@pytest.mark.parametrize("dy,dx", [(1, -1), (-2, 2), (2, 0), (0, -2)])
def test_shift_search(reader, dy, dx):
    index = ascii_uppercase.index("K")
    template = reader.templates[index]
    shifted = np.roll(template, (dy, dx), axis=(0, 1))
    fixed = cv2.matchTemplate(shifted, template, cv2.TM_CCOEFF_NORMED)[0, 0]
    score = reader._match_scores(shifted)[index]
    assert score == pytest.approx(1.0, abs=1e-5)
    assert score > fixed


def test_shift_limits():
    with pytest.raises(ValueError):
        Settings(max_shift=3)
    with pytest.raises(ValueError):
        Settings(max_shift=-1)


def test_two_stage_gate(reader, monkeypatch):
    # A perfect template match should skip refinement. A rejected score must trigger it.
    raw = np.frombuffer((ROOT / FONTS[0] / "K.png").read_bytes(), np.uint8)
    image = cv2.imdecode(raw, 0)
    calls = []
    original = reader._match_scores

    def track(mask):
        calls.append(mask)
        return original(mask)

    monkeypatch.setattr(reader, "_match_scores", track)
    assert reader.read_cell(image).char == "K"
    assert not calls
    monkeypatch.setattr(reader, "_fixed_scores", lambda mask: np.zeros(len(reader.templates)))
    assert reader.read_cell(image).char == "K"
    assert len(calls) == 1
    assert not reader.read_cell(np.full_like(image, 255)).valid
    assert len(calls) == 1


def test_refinement_threshold():
    with pytest.raises(ValueError):
        Settings(refine_below=1.1)
