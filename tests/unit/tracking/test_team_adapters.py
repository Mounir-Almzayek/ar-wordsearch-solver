"""T4 adapter and refresh contract tests, independent of other feature branches."""

from dataclasses import dataclass

import cv2
import numpy as np

from ar_wordsearch.pipeline.t4_adapters import adapt_cell_readings, adapt_grid_geometry
from ar_wordsearch.pipeline.t4_session import Detection, _align_refresh, _canonical_corners
from ar_wordsearch.tracking.models import PoseEstimate
from ar_wordsearch.tracking.pose import project_points


@dataclass(frozen=True)
class Cell:
    char: str | None
    confidence: float
    candidates: tuple[str, ...] = ("A", "B", "C")

    @property
    def valid(self) -> bool:
        return self.char is not None


def test_t2_boundary_conversion_matches_raw_cell_centers():
    h = np.array([[0.7, 0.1, 50], [-0.05, 0.8, 24], [0.0001, 0.0002, 1]])
    shape = (8, 12)
    d = adapt_grid_geometry(h, shape, 32, (360, 640), (721, 1281))
    # T2 uses continuous cell centers, T4 uses raster coordinates.
    g = np.array([[15.5, 15.5], [367.5, 239.5]], np.float32)
    expected_d = project_points(h, g + 0.5)
    scale = np.array([1281 / 640, 721 / 360])
    expected_f = (expected_d + 0.5) * scale - 0.5
    assert np.allclose(project_points(d.h_g2f, g), expected_f, atol=1e-4)
    assert np.allclose(d.corners_f, project_points(d.h_g2f, _canonical_corners(shape, 32)))


def test_refresh_preserves_non_square_grid_orientation_and_raster():
    shape = (8, 12)
    corners = np.float32([[75, 35], [470, 80], [430, 340], [45, 295]])
    previous = Detection(
        cv2.getPerspectiveTransform(_canonical_corners(shape, 32), corners),
        corners,
        shape,
        32,
    )
    tracked = PoseEstimate(True, previous.h_g2f, corners)
    for k in range(4):
        new_shape = shape[::-1] if k % 2 else shape
        shifted = np.roll(corners, k, axis=0)
        candidate = Detection(
            cv2.getPerspectiveTransform(_canonical_corners(new_shape, 48), shifted),
            shifted,
            new_shape,
            48,
        )
        aligned = _align_refresh(candidate, previous, tracked)
        assert aligned.shape == shape and aligned.cell_px == 32
        assert np.allclose(aligned.corners_f, corners)
        assert np.allclose(aligned.h_g2f, previous.h_g2f)


def test_t3_evidence_and_low_confidence_are_not_inflated():
    readings = np.array(
        [[Cell("A", 0.012), Cell(None, 0)], [Cell("AB", 0.9), Cell("C", float("nan"))]],
        dtype=object,
    )
    adapted = adapt_cell_readings(readings)
    assert adapted.letters.tolist() == [["A", ""], ["", ""]]
    assert adapted.visible.tolist() == [[True, False], [False, False]]
    assert adapted.confidence[0, 0] == 0.012
    assert adapted.evidence[0, 0].candidates == ("A", "B", "C")
    assert not adapted.evidence.flags.writeable


def test_orientation_memo_rejects_changed_texture_but_not_same_grid():
    from ar_wordsearch.pipeline.t4_adapters import OrientationMemo

    rng = np.random.default_rng(42)
    grid = rng.integers(0, 256, (256, 384), dtype=np.uint8)
    memo = OrientationMemo()
    memo.remember(grid, (8, 12), 2)
    assert memo.lookup(grid.copy(), (8, 12)) == 2
    assert memo.lookup(np.rot90(grid).copy(), (12, 8)) is None
    other = rng.integers(0, 256, grid.shape, dtype=np.uint8)
    assert memo.lookup(other, (8, 12)) is None
    memo.reset()
    assert memo.lookup(grid, (8, 12)) is None
