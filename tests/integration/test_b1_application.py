"""Controlled camera-frame integration, without hardcoded runtime recognition."""

from concurrent.futures import Future

import cv2
import numpy as np
import pytest

from ar_wordsearch.alphabet import ARABIC
from ar_wordsearch.pipeline import stages
from ar_wordsearch.recognition.arabic.preview import ROOT
from ar_wordsearch.search.solver import solve
from ar_wordsearch.video.source import FramePacket


class Inline:
    def submit(self, function, *args):
        f = Future()
        f.set_result(function(*args))
        return f


def test_arabic_page_through_camera_pipeline():
    rng = np.random.default_rng(42)
    grid = rng.choice(list(ARABIC), size=(8, 8))
    # Three known paths and two absent/remaining targets; truth is independent of the reader.
    words = (
        "\u0634\u0645\u0633",
        "\u0642\u0645\u0631",
        "\u0646\u062c\u0645",
        "\u0628\u062d\u0631",
        "\u0644\u064a\u0644",
    )
    grid[0, :3] = list(words[0][::-1])
    grid[1:4, 4] = list(words[1])
    grid[5, 1:4] = list(words[2])
    expected_paths = (
        (((0, 2), (0, 1), (0, 0)),),
        (((1, 4), (2, 4), (3, 4)),),
        (((5, 1), (5, 2), (5, 3)),),
        (),
        (),
    )
    frame = np.full((720, 1280, 3), 245, np.uint8)
    x, y, cell = 360, 80, 68
    cv2.rectangle(frame, (x - 8, y - 8), (x + 8 * cell + 8, y + 8 * cell + 8), (0, 0, 0), 4)
    for r, c in np.ndindex(grid.shape):
        raw = cv2.imdecode(
            np.frombuffer(
                (ROOT / "NotoNaskhArabic" / "full" / (grid[r, c] + ".png")).read_bytes(), np.uint8
            ),
            0,
        )
        glyph = cv2.resize(raw, (cell, cell), interpolation=cv2.INTER_AREA)
        frame[y + r * cell : y + (r + 1) * cell, x + c * cell : x + (c + 1) * cell] = cv2.cvtColor(
            glyph, cv2.COLOR_GRAY2BGR
        )
    controller = stages.build_controller(words, Inline())
    for i in range(35):
        step = controller.step(FramePacket(i, i / 30, frame))
        if step.metrics.overlay == "drawn":
            break
    assert step.metrics.overlay == "drawn", (step.metrics, controller.searches)
    results = controller.renderer.solution.results
    assert [r.status for r in results] == ["EXACT"] * 3 + ["NOT_FOUND"] * 2
    assert tuple(tuple(h.path for h in r.hits) for r in results) == expected_paths
    for i in range(35, 40):
        blank = np.full_like(frame, 245)
        step = controller.step(FramePacket(i, i / 30, blank))
    assert step.metrics.overlay != "drawn"


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_arabic_orientation_and_path(turns):
    rng = np.random.default_rng(42)
    grid = rng.choice(list(ARABIC), size=(8, 8))
    words = ("\u0634\u0645\u0633", "\u0642\u0645\u0631", "\u0646\u062c\u0645")
    grid[0, :3] = list(words[0][::-1])
    grid[1:4, 4] = list(words[1])
    grid[5, 1:4] = list(words[2])
    cell = stages.CELL_PX
    image = np.full((8 * cell, 8 * cell), 255, np.uint8)
    for r, c in np.ndindex(grid.shape):
        raw = cv2.imdecode(
            np.frombuffer(
                (ROOT / "NotoNaskhArabic" / "full" / (grid[r, c] + ".png")).read_bytes(), np.uint8
            ),
            0,
        )
        image[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = cv2.resize(
            raw, (cell, cell), interpolation=cv2.INTER_AREA
        )
    readings = stages.LetterReader(words).read(np.rot90(image, turns).copy(), 1)
    assert readings is not None
    results = solve(readings, words)
    expected_paths = (((0, 2), (0, 1), (0, 0)), ((1, 4), (2, 4), (3, 4)), ((5, 1), (5, 2), (5, 3)))

    def rotated(point):
        r, c = point
        for _ in range(turns):
            r, c = 7 - c, r
        return r, c

    for result, path in zip(results, expected_paths):
        assert result.status == "EXACT"
        assert tuple(h.path for h in result.hits) == (tuple(rotated(p) for p in path),)
