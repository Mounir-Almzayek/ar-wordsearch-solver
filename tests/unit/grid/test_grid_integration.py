"""Independent geometry acceptance checks on generated grids, not camera evidence."""

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid import detect
from ar_wordsearch.grid.t2_homography import compute_homography, transform_points
from scripts.t5.t5_demo import draw_page


@pytest.mark.parametrize("shape", [(8, 8), (10, 10), (12, 12), (16, 16), (8, 16), (16, 8)])
def test_grid_dimensions_and_neighbors(shape):
    rng = np.random.default_rng(20261226)
    grid = rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), shape)
    rendered = draw_page(grid, 35, 18)
    gray = cv2.cvtColor(rendered, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    result = detect(gray, mask)
    assert result is not None
    assert (result.grid.rows, result.grid.cols) in (shape, shape[::-1])
    rows, cols = result.grid.rows, result.grid.cols
    assert len(result.cells) == rows and all(len(row) == cols for row in result.cells)
    assert len(result.cells[0][0].neighbors) == 3
    assert len(result.cells[1][1].neighbors) == 8
    expected = np.array(
        [
            [14, 14],
            [gray.shape[1] - 15, 14],
            [gray.shape[1] - 15, gray.shape[0] - 15],
            [14, gray.shape[0] - 15],
        ]
    )
    assert max(min(np.linalg.norm(p - q) for q in expected) for p in result.corners_f) < 12


@pytest.mark.parametrize("kind", ["blank", "rectangle"])
def test_negative_frame(kind):
    gray = np.full((480, 640), 255, np.uint8)
    if kind == "rectangle":
        cv2.rectangle(gray, (50, 50), (590, 430), 0, 4)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    assert detect(gray, mask) is None


def test_homography_matches_opencv_independent_reference():
    src = np.float32([[31, 47], [390, 22], [420, 331], [12, 290]])
    dst = np.float32([[0, 0], [300, 0], [300, 240], [0, 240]])
    samples = np.float64([[70, 90], [200, 150], [350, 260]])
    h = compute_homography(src, dst)
    reference = cv2.getPerspectiveTransform(src, dst)
    assert np.allclose(
        transform_points(samples, h),
        cv2.perspectiveTransform(samples[None], reference)[0],
        atol=1e-5,
    )
    assert np.allclose(
        transform_points(transform_points(samples, h), np.linalg.inv(h)), samples, atol=1e-7
    )
