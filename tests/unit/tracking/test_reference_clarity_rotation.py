"""Regressions on supplied puzzle textures, never used by runtime recognition."""

import cv2
import numpy as np
import pytest

from ar_wordsearch.tracking.clarity import ClearGridGate
from ar_wordsearch.tracking.optical_flow import OpticalFlowTracker
from scripts.t4.reference_tracking_validation import REFERENCES, SIZE, corners_at, load_reference


@pytest.mark.parametrize("reference", REFERENCES, ids=["example1", "example2"])
def test_reference_180_degree_alias_is_corrected_or_rejected(reference):
    name, cells, corners, _ = reference
    grid = load_reference(name, cells, corners)
    h0, c0 = corners_at(0, grid.shape[0])
    tracker = OpticalFlowTracker()
    frame = cv2.warpPerspective(grid, h0, SIZE, borderValue=100)
    assert tracker.initialize(frame, h0, c0).valid
    h, expected = corners_at(180, grid.shape[0])
    rotated = cv2.warpPerspective(grid, h, SIZE, borderValue=100)
    pose = tracker.update(rotated)
    # Never accept a 180-degree orientation alias as a good pose.
    assert pose.valid, pose.reason
    np.testing.assert_allclose(pose.corners_f, expected, atol=5.0)


@pytest.mark.parametrize("reference", REFERENCES, ids=["example1", "example2"])
def test_reference_clarity_rejects_crop_and_opaque_cover(reference):
    name, cells, points, _ = reference
    grid = load_reference(name, cells, points)
    end = grid.shape[0] - 1
    corners = np.array([[0, 0], [end, 0], [end, end], [0, end]], np.float32)
    gate = ClearGridGate()
    for _ in range(3):
        result = gate.update(grid, (cells, cells), corners, grid.shape, stable=True)
    assert result.ready
    clipped = corners.copy()
    clipped[0, 0] = -1
    assert not gate.update(grid, (cells, cells), clipped, grid.shape, stable=True).ready
    covered = grid.copy()
    covered[: grid.shape[0] // 4] = 130
    for _ in range(4):
        result = gate.update(covered, (cells, cells), corners, grid.shape, stable=True)
    assert not result.ready
