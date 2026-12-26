"""Regressions for bounded timestamp adaptation and verified point renewal."""

import cv2
import numpy as np

from ar_wordsearch.tracking.config import StabilityConfig
from ar_wordsearch.tracking.models import Correspondences
from ar_wordsearch.tracking.optical_flow import OpticalFlowTracker
from ar_wordsearch.tracking.stability import StabilityGate
from scripts.t4.benchmark_tracking import make_frame, make_grid


def test_slow_capture_motion_is_measured_per_second():
    gate = StabilityGate(StabilityConfig(stable_frames=2, enter_motion_px=3, exit_motion_px=5))
    gray = np.zeros((100, 100), np.uint8)
    gray[::4] = 255
    corners = np.array([[0, 0], [99, 0], [99, 99], [0, 99]], np.float32)
    for i in range(3):
        result = gate.update(gray, corners + [i * 6, 0], timestamp=i / 10)
    assert result.stable
    assert not gate.update(gray, corners + [100, 0], timestamp=0.3).stable
    assert not gate.update(gray, corners + [100, 0], timestamp=2.0).stable


def test_renewal_restores_spatial_support_without_replacing_keyframe():
    cv2.setNumThreads(1)
    frame, matrix, corners, _ = make_frame(make_grid(), 0, 120, "static")
    tracker = OpticalFlowTracker()
    assert tracker.initialize(frame, matrix, corners).valid
    anchor = tracker.keyframe._reference_structure
    # Keep a sparse but well-distributed subset, simulating prior feature loss.
    pairs = tracker._pairs
    ids = np.linspace(0, len(pairs.frame) - 1, 25, dtype=int)
    tracker._pairs = Correspondences(pairs.grid[ids], pairs.frame[ids])
    result = tracker.update(frame)
    assert result.valid
    assert len(tracker._pairs.frame) > 25
    assert tracker.keyframe._reference_structure is anchor
    assert not tracker.update(np.full_like(frame, 100)).valid
