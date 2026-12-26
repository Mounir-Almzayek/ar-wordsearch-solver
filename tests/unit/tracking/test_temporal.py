import cv2
import numpy as np
import pytest

from ar_wordsearch.pipeline.state import StateInput, TrackingState, transition
from ar_wordsearch.pipeline.tracking_policy import TrackingPolicy
from ar_wordsearch.pipeline.voting import TemporalVoter
from ar_wordsearch.tracking.config import StabilityConfig
from ar_wordsearch.tracking.stability import StabilityGate


def test_five_states_and_safe_loss():
    state = TrackingState.SEARCH
    for event, expected in [
        (StateInput(pose_valid=True, detection_valid=True), TrackingState.LOCK),
        (StateInput(pose_valid=True, stable=True), TrackingState.READ),
        (StateInput(pose_valid=True, stable=True, matrix_ready=True), TrackingState.TRACK),
        (StateInput(), TrackingState.LOST),
        (StateInput(), TrackingState.SEARCH),
    ]:
        state = transition(state, event)
        assert state is expected


def test_suspected_swap_blocks_track():
    event = StateInput(pose_valid=True, stable=True, identity_suspect=True)
    assert transition(TrackingState.TRACK, event) is TrackingState.LOCK
    assert transition(TrackingState.LOCK, event) is TrackingState.LOCK
    assert transition(TrackingState.TRACK, StateInput(reset=True)) is TrackingState.SEARCH


def test_stability_hysteresis_and_blur():
    gate = StabilityGate(StabilityConfig(stable_frames=3))
    gray = np.zeros((100, 100), np.uint8)
    gray[::4, :] = 255
    corners = np.array([[0, 0], [99, 0], [99, 99], [0, 99]], np.float32)
    for _ in range(4):
        result = gate.update(gray, corners)
    assert result.stable
    assert gate.update(gray, corners + 1.4).stable
    assert not gate.update(gray, corners + 10).stable
    blurred = cv2.GaussianBlur(gray, (15, 15), 5)
    for _ in range(5):
        result = gate.update(blurred, corners + 10)
    assert not result.stable


def test_voting_rejects_occlusion_and_transient_errors():
    voter = TemporalVoter((8, 8))
    letters = np.full((8, 8), "A")
    scores = np.full((8, 8), 0.9)
    visible = np.ones((8, 8), bool)
    visible[0, 0] = False
    for _ in range(4):
        assert voter.update(letters, scores, visible, stable=True).matrix is None
    visible[0, 0] = True
    for _ in range(3):
        result = voter.update(letters, scores, visible, stable=True)
    assert result.changed and result.revision == 1
    wrong = letters.copy()
    wrong[0, 0] = "B"
    result = voter.update(wrong, scores, visible, stable=True)
    assert not result.changed and result.matrix[0][0] == "A"
    for _ in range(7):
        result = voter.update(wrong, scores, visible, stable=True)
    assert result.revision == 2 and result.matrix[0][0] == "B"
    assert voter.update(wrong, scores, visible, stable=False).revision == 2
    voter.reset()
    assert voter.update(letters, scores, visible, stable=True).matrix is None


def test_voting_rejects_non_normalized_confidence():
    voter = TemporalVoter((8, 8))
    with pytest.raises(ValueError):
        voter.update(np.full((8, 8), "A"), np.full((8, 8), 2), np.ones((8, 8)), stable=True)


def test_scheduler_counts_actual_detection_calls():
    policy = TrackingPolicy()
    for frame_id in range(180):
        request = policy.request(frame_id)
        if request.detect:
            policy.record_detection(frame_id)
        if request.probe_identity:
            policy.record_probe(frame_id)
        policy.observe(
            StateInput(
                pose_valid=True, detection_valid=request.detect, stable=True, matrix_ready=True
            )
        )
    assert policy.state is TrackingState.TRACK
    assert policy.detections == 4
    assert policy.detection_ratio <= 0.2


def test_low_feature_refresh_is_rate_limited_while_tracking():
    policy = TrackingPolicy()
    for frame_id in range(100):
        request = policy.request(frame_id, needs_refresh=True)
        if request.detect:
            policy.record_detection(frame_id)
        policy.observe(
            StateInput(
                pose_valid=True, detection_valid=request.detect, stable=True, matrix_ready=True
            )
        )
    assert policy.state is TrackingState.TRACK
    assert policy.detections == 10
    assert policy.detection_ratio <= 0.2
