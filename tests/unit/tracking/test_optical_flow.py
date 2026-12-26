import cv2
import numpy as np

from ar_wordsearch.tracking.optical_flow import OpticalFlowTracker
from ar_wordsearch.tracking.pose import project_points


def _scene():
    image = np.full((480, 640), 235, np.uint8)
    rng = np.random.default_rng(11)
    for x, y in rng.integers([120, 100], [520, 380], size=(350, 2)):
        cv2.circle(image, (int(x), int(y)), 3, 25, -1)
    corners = np.array([[110, 90], [530, 90], [530, 390], [110, 390]], np.float32)
    return image, corners


def test_tracking_translation_and_loss():
    frame, corners = _scene()
    tracker = OpticalFlowTracker()
    assert tracker.initialize(frame, np.eye(3), corners).valid
    h = np.array([[1.0, 0.0, 6.0], [0.0, 1.0, -4.0], [0.0, 0.0, 1.0]])
    moved = cv2.warpPerspective(frame, h, (640, 480), borderValue=235)
    pose = tracker.update(moved)
    assert pose.valid, pose.reason
    np.testing.assert_allclose(pose.corners_f, project_points(h, corners), atol=1.5)
    lost = tracker.update(np.full_like(frame, 235))
    assert not lost.valid
    assert lost.h_g2f is None
    assert not tracker.update(frame).valid


def test_tracking_partial_occlusion():
    frame, corners = _scene()
    tracker = OpticalFlowTracker()
    assert tracker.initialize(frame, np.eye(3), corners).valid
    h = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 3.0], [0.0, 0.0, 1.0]])
    moved = cv2.warpPerspective(frame, h, (640, 480), borderValue=235)
    # Cover the left quarter of the grid with an opaque rectangle.
    moved[93:393, 115:220] = 125
    pose = tracker.update(moved)
    assert pose.valid, pose.reason
    np.testing.assert_allclose(pose.corners_f, project_points(h, corners), atol=3.0)


def test_no_features_or_frame_shape_change():
    frame, corners = _scene()
    tracker = OpticalFlowTracker()
    assert not tracker.initialize(np.full_like(frame, 235), np.eye(3), corners).valid
    assert tracker.initialize(frame, np.eye(3), corners).valid
    assert not tracker.update(frame[:240]).valid
