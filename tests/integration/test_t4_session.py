"""Exercise the actual T4 session with oracle geometry and a synthetic reader."""

import cv2
import numpy as np

from ar_wordsearch.pipeline.state import TrackingState
from ar_wordsearch.pipeline.t4_session import Detection, Reading, TrackingSession
from ar_wordsearch.tracking.config import PolicyConfig, StabilityConfig


def _grid(letter):
    grid = np.full((256, 256), 230, np.uint8)
    for row in range(8):
        for col in range(8):
            cv2.putText(
                grid,
                letter,
                (col * 32 + 5, row * 32 + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                25,
                2,
            )
    return grid


def _setup():
    corners = np.array([[60, 40], [315, 40], [315, 295], [60, 295]], np.float32)
    matrix = np.array([[1.0, 0, 60], [0, 1.0, 40], [0, 0, 1.0]])
    current = {"letter": "A", "present": True, "reads": 0}

    def detect(_frame):
        return Detection(matrix, corners, (8, 8), 32) if current["present"] else None

    def read(_grid):
        current["reads"] += 1
        return Reading(
            np.full((8, 8), current["letter"]),
            np.full((8, 8), 0.95),
            np.ones((8, 8), bool),
        )

    def frame():
        image = np.full((360, 480), 100, np.uint8)
        if current["present"]:
            image[40:296, 60:316] = _grid(current["letter"])
        return image

    session = TrackingSession(
        detect,
        read,
        stability=StabilityConfig(stable_frames=2),
        policy=PolicyConfig(identity_probe_interval=2),
    )
    return session, current, frame


def test_session_bootstrap_search_once_and_loss_recovery():
    session, current, frame = _setup()
    results = [session.step(frame(), i, verified_clear=True) for i in range(20)]
    searches = [result for result in results if result.matrix_to_search is not None]
    assert len(searches) == 1
    old = searches[0].version
    assert results[-1].state is TrackingState.TRACK
    assert results[-1].overlay_allowed
    current["present"] = False
    lost = session.step(frame(), 20)
    assert not lost.overlay_allowed
    assert lost.state is TrackingState.LOST
    current["present"] = True
    resumed = [session.step(frame(), i, verified_clear=True) for i in range(21, 45)]
    assert resumed[-1].overlay_allowed
    assert resumed[-1].version == old
    assert not any(result.matrix_to_search is not None for result in resumed)


def test_session_swap_never_reuses_old_version_after_confirmation():
    session, current, frame = _setup()
    results = [session.step(frame(), i, verified_clear=True) for i in range(20)]
    old = results[-1].version
    current["present"] = False
    session.step(frame(), 20)
    current["present"] = True
    current["letter"] = "B"
    swapped = [session.step(frame(), i, verified_clear=True) for i in range(21, 60)]
    new_searches = [result for result in swapped if result.matrix_to_search is not None]
    assert len(new_searches) == 1
    assert new_searches[0].version != old
    assert new_searches[0].matrix_to_search[0][0] == "B"
    assert not any(result.overlay_allowed and result.version == old for result in swapped)
    assert swapped[-1].overlay_allowed


def test_session_respects_explicit_clear_veto():
    session, current, frame = _setup()
    results = [session.step(frame(), i, verified_clear=False) for i in range(15)]
    assert current["reads"] == 0
    assert not any(result.overlay_allowed for result in results)
    assert not any(result.matrix_to_search is not None for result in results)


def test_session_ignores_duplicate_frame_id():
    session, _, frame = _setup()
    session.step(frame(), 0)
    try:
        session.step(frame(), 0)
    except ValueError:
        pass
    else:
        raise AssertionError("A duplicate frame must not vote twice")


def test_session_hides_solution_during_broad_ambiguous_change():
    session, current, frame = _setup()
    results = [session.step(frame(), i, verified_clear=True) for i in range(20)]
    assert results[-1].overlay_allowed
    current["letter"] = "B"
    changed = session.step(frame(), 20, verified_clear=False)
    assert not changed.overlay_allowed
    assert changed.matrix_to_search is None


def test_automatic_bootstrap_without_operator():
    session, _, frame = _setup()
    results = [session.step(frame(), i) for i in range(20)]
    assert len([r for r in results if r.matrix_to_search is not None]) == 1
    assert results[-1].overlay_allowed
    assert results[-1].clarity.ready


def test_automatic_gate_blocks_covered_bootstrap_even_with_oracle_reader():
    session, current, frame = _setup()
    for i in range(25):
        image = frame()
        image[40:104, 60:316] = 125
        result = session.step(image, i, verified_clear=True)
        assert not result.overlay_allowed
        assert result.matrix_to_search is None
    assert current["reads"] == 0


def test_low_confidence_reader_uses_one_consistent_threshold_and_preserves_evidence():
    from ar_wordsearch.tracking.config import SessionConfig

    session, _, frame = _setup()
    original_reader = session.reader
    evidence = np.full((8, 8), "raw top-three evidence", dtype=object)

    def ambiguous_reader(grid):
        result = original_reader(grid)
        return Reading(result.letters, np.full((8, 8), 0.02), result.visible, evidence)

    session.reader = ambiguous_reader
    session.config = SessionConfig(min_reader_confidence=0.01, min_current_agreement=1.0)
    results = [session.step(frame(), i) for i in range(20)]
    accepted = [result for result in results if result.matrix_to_search is not None]
    assert len(accepted) == 1 and results[-1].overlay_allowed
    assert np.array_equal(accepted[0].search_evidence, evidence)
    assert not accepted[0].search_evidence.flags.writeable
    assert all(r.search_evidence is None for r in results if r.matrix_to_search is None)


def test_refresh_with_new_cell_raster_keeps_content_and_search_token():
    session, _, frame = _setup()
    original_detector = session.detector
    results = [session.step(frame(), i) for i in range(20)]
    token = results[-1].version
    original = original_detector(frame())
    assert original is not None

    def detect(_frame):
        shape, p = original.shape, 48
        width, height = shape[1] * p, shape[0] * p
        canonical = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
        h = cv2.getPerspectiveTransform(canonical, original.corners_f)
        return Detection(h, original.corners_f, shape, p)

    session.detector = detect
    resumed = [session.step(frame(), i) for i in range(20, 70)]
    assert resumed[-1].overlay_allowed
    assert resumed[-1].version == token
    assert not any(result.matrix_to_search is not None for result in resumed)


def test_reader_candidate_evidence_never_attached_to_a_different_voted_letter():
    session, _, frame = _setup()
    original_reader = session.reader
    evidence = np.full((8, 8), "raw candidates", dtype=object)
    reads = 0

    def reader(grid):
        nonlocal reads
        reads += 1
        data = original_reader(grid)
        letters = data.letters.copy()
        confidence = data.confidence.copy()
        if reads % 3 == 0:
            letters[0, 0] = "B"  # differs from consensus at the first possible commit
            confidence[0, 0] = 0.4
        return Reading(letters, confidence, data.visible, evidence)

    session.reader = reader
    results = [session.step(frame(), i) for i in range(20)]
    accepted = [r for r in results if r.matrix_to_search is not None]
    assert len(accepted) == 1
    assert accepted[0].matrix_to_search[0][0] == "A"
    assert accepted[0].search_evidence is not None
    assert results[-1].overlay_allowed


def test_identity_probes_skip_unchanged_grid_but_force_periodic_read_audit():
    from ar_wordsearch.tracking.config import SessionConfig

    session, current, frame = _setup()
    session.config = SessionConfig(identity_reader_audit_interval=20)
    early = [session.step(frame(), i) for i in range(20)]
    initial_reads = current["reads"]
    assert initial_reads == 3
    assert early[-1].overlay_allowed
    later = [session.step(frame(), i) for i in range(20, 45)]
    assert current["reads"] >= initial_reads + 3
    assert later[-1].overlay_allowed and later[-1].version == early[-1].version
    assert not any(result.matrix_to_search is not None for result in later)


def test_failed_flow_recovers_geometry_immediately_without_reusing_old_solution(monkeypatch):
    from ar_wordsearch.tracking.models import PoseEstimate

    session, current, frame = _setup()
    old = None
    for i in range(20):
        result = session.step(frame(), i)
        old = result.version
    assert result.overlay_allowed
    monkeypatch.setattr(session.tracker, "update", lambda _: PoseEstimate.failure("forced_loss"))
    current["letter"] = "B"
    recovered = session.step(frame(), 20)
    assert recovered.detection_ran
    assert recovered.pose.valid
    assert not recovered.overlay_allowed
    assert recovered.version == old
    following = [session.step(frame(), i) for i in range(21, 60)]
    assert not any(r.overlay_allowed and r.version == old for r in following)
    assert following[-1].overlay_allowed and following[-1].version != old


def test_steady_recovery_invalidates_background_epoch(monkeypatch):
    from ar_wordsearch.pipeline.steady_session import SteadySession
    from ar_wordsearch.tracking.models import PoseEstimate

    source, current, frame = _setup()
    session = SteadySession(
        source.detector, source.reader, stability=StabilityConfig(stable_frames=2)
    )
    for i in range(20):
        result = session.step(frame(), i)
    assert result.overlay_allowed
    track = session.track
    monkeypatch.setattr(session.tracker, "update", lambda _: PoseEstimate.failure("forced_loss"))
    monkeypatch.setattr(session, "_continued", lambda _: None)
    current["letter"] = "B"
    recovered = session.step(frame(), 20)
    assert recovered.pose.valid and not recovered.overlay_allowed
    assert session.track != track
