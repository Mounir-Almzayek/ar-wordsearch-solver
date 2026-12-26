"""T4-only composition with an injected oracle detector and mock reader."""

import cv2
import numpy as np

from ar_wordsearch.pipeline.state import StateInput, TrackingState
from ar_wordsearch.pipeline.tracking_policy import TrackingPolicy
from ar_wordsearch.pipeline.voting import TemporalVoter
from ar_wordsearch.tracking.optical_flow import OpticalFlowTracker
from ar_wordsearch.tracking.stability import StabilityGate


def test_static_scene_runs_light_path_and_searches_once():
    rng = np.random.default_rng(7)
    frame = np.full((360, 480), 230, np.uint8)
    for x, y in rng.integers([60, 60], [420, 300], size=(350, 2)):
        cv2.circle(frame, (int(x), int(y)), 3, 20, -1)
    corners = np.array([[50, 50], [430, 50], [430, 310], [50, 310]], np.float32)
    tracker = OpticalFlowTracker()
    gate = StabilityGate()
    policy = TrackingPolicy()
    voter = TemporalVoter((8, 8))
    letters = np.full((8, 8), "K")
    confidence = np.full((8, 8), 0.9)
    visible = np.ones((8, 8), bool)
    searches = 0
    ready = False

    for frame_id in range(100):
        request = policy.request(frame_id, needs_refresh=tracker.needs_refresh)
        if request.detect:
            # Oracle geometry stands in for T2; no detector is implemented here.
            policy.record_detection(frame_id)
            pose = tracker.initialize(frame, np.eye(3), corners)
        else:
            pose = tracker.update(frame)
        quality = gate.update(frame[50:311, 50:431], pose.corners_f)
        if request.read and quality.stable and pose.valid:
            result = voter.update(letters, confidence, visible, stable=True)
            ready = result.matrix is not None
            searches += int(result.changed)
        policy.observe(
            StateInput(
                pose_valid=pose.valid,
                detection_valid=request.detect and pose.valid,
                stable=quality.stable,
                matrix_ready=ready,
            )
        )
    assert policy.state is TrackingState.TRACK
    assert policy.detection_ratio <= 0.2
    assert searches == 1
