import cv2
import numpy as np
import pytest

from ar_wordsearch.ar.canvas import Overlay, cell_center, draw_overlay
from ar_wordsearch.ar.projection import (
    PoseSmoother,
    SmootherConfig,
    composite,
    corner_errors,
    grid_corners,
    pose_from_corners,
    project_corners,
)
from ar_wordsearch.search.solver import WordHit, WordResult

P = 24
SHAPE = (8, 12)
FRAME = (720, 1280)


def camera_view(points_g, angle=0.0, tilt=0.0, distance=900.0):
    """Reference projection by a 3D pinhole camera, independent of the homography code."""
    center = np.array([SHAPE[1] * P, SHAPE[0] * P]) / 2 - 0.5
    page = np.column_stack((np.asarray(points_g, float) - center, np.zeros(len(points_g))))
    a, t = np.radians((angle, tilt))
    spin = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    lean = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    camera = page @ (lean @ spin).T + (0, 0, distance)
    return camera[:, :2] / camera[:, 2:] * 1500 + (640, 360)


def test_grid_corners_are_half_a_cell_from_the_outer_letters():
    # Literal values: pixel centers are integers, so the outer boundary starts at -0.5.
    assert grid_corners(SHAPE, P).tolist() == [
        [-0.5, -0.5],
        [287.5, -0.5],
        [287.5, 191.5],
        [-0.5, 191.5],
    ]
    assert np.allclose(np.subtract(cell_center(0, 0, P), grid_corners(SHAPE, P)[0]), P / 2)
    assert np.allclose(grid_corners(SHAPE, P)[2] - cell_center(7, 11, P), P / 2)


def view(**pose):
    return pose_from_corners(camera_view(grid_corners(SHAPE, P), **pose), SHAPE, P)


def dot(row, col):
    """Small opaque disc at one cell center."""
    layer = np.zeros((SHAPE[0] * P, SHAPE[1] * P, 4), np.uint8)
    x, y = cell_center(row, col, P)
    center = round(x * 16), round(y * 16)
    cv2.circle(layer, center, 4 * 16, (255, 255, 255, 255), cv2.FILLED, cv2.LINE_AA, 4)
    return Overlay(layer, SHAPE, P)


@pytest.mark.parametrize("angle", [0, 45, 90, 180, 270, 317])
@pytest.mark.parametrize("tilt", [0, 45])
def test_rendered_cell_lands_on_the_camera_projection(angle, tilt):
    h = view(angle=angle, tilt=tilt)
    black = np.zeros((*FRAME, 3), np.uint8)
    for row, col in ((0, 0), (3, 7), (7, 11)):
        ink = composite(black, dot(row, col), h)[..., 0].astype(float)
        y, x = np.nonzero(ink)
        w = ink[y, x]
        measured = (x * w).sum() / w.sum(), (y * w).sum() / w.sum()
        expected = camera_view([cell_center(row, col, P)], angle, tilt)[0]
        assert np.linalg.norm(np.subtract(measured, expected)) < 0.35


def test_corner_error_uses_the_supplied_reference():
    h = view(angle=30, tilt=20)
    reference = camera_view(grid_corners(SHAPE, P), 30, 20)
    assert corner_errors(h, reference, SHAPE, P).max() < 0.01
    assert np.allclose(corner_errors(h, reference + (3, 4), SHAPE, P), 5, atol=0.01)
    # Error does not depend on homography scale.
    assert np.allclose(corner_errors(-7 * h, reference, SHAPE, P), 0, atol=0.01)
    with pytest.raises(ValueError):
        corner_errors(h, reference[:3], SHAPE, P)


def test_undrawable_poses_are_rejected():
    flat = np.eye(3)
    flat[1, 1] = 0
    horizon = np.eye(3)
    horizon[2, 0] = -1 / (P * 4)
    for pose in (None, np.zeros((3, 3)), np.full((3, 3), np.nan), flat, horizon):
        assert project_corners(pose, SHAPE, P) is None
    crossed = np.float32([[100, 100], [400, 400], [400, 100], [100, 400]])
    assert project_corners(pose_from_corners(crossed, SHAPE, P), SHAPE, P) is None
    with pytest.raises(ValueError):
        project_corners(np.eye(4), SHAPE, P)


def overlay_and_frame():
    path = tuple((4, c) for c in range(2, 9))
    hit = WordHit("CAMERAS", path, (0, 1), (), None, "EXACT")
    frame = np.random.default_rng(3).integers(0, 256, (*FRAME, 3), np.uint8)
    return draw_overlay([WordResult("CAMERAS", "EXACT", (hit,))], SHAPE, P), frame


def test_alpha_blend_changes_only_the_stroke_and_keeps_the_input():
    overlay, frame = overlay_and_frame()
    original = frame.copy()
    h = view(angle=20, tilt=30)
    output = composite(frame, overlay, h)
    assert np.array_equal(frame, original)
    alpha = cv2.warpPerspective(overlay.bgra, h, FRAME[::-1])[..., 3]
    assert np.array_equal(output[alpha == 0], frame[alpha == 0])
    solid = alpha == overlay.bgra[..., 3].max()
    a = int(alpha.max()) / 255
    color = overlay.bgra[4 * P + P // 2, 5 * P, :3]
    expected = frame[solid] * (1 - a) + color
    assert np.abs(output[solid] - expected).max() <= 1.5


def test_occluded_cells_are_not_drawn():
    overlay, frame = overlay_and_frame()
    h = view(angle=20, tilt=30)
    mask = np.zeros(overlay.bgra.shape[:2], bool)
    mask[:, 4 * P : 6 * P] = True
    output = composite(frame, overlay, h, mask)
    changed = (output != frame).any(axis=2)
    covered = cv2.warpPerspective(mask.astype(np.uint8) * 255, h, FRAME[::-1]) == 255
    assert changed.any() and not changed[covered].any()
    assert np.array_equal(composite(frame, overlay, h, np.ones_like(mask)), frame)
    for bad in (mask[:-1], mask.astype(np.uint8)):
        with pytest.raises(ValueError):
            composite(frame, overlay, h, bad)


def test_grid_partly_or_fully_outside_the_frame():
    overlay, frame = overlay_and_frame()
    for move in ((-700, 0), (500, 300), (5000, 0)):
        shift = np.array([[1, 0, move[0]], [0, 1, move[1]], [0, 0, 1.0]])
        h = shift @ view(angle=10)
        output = composite(frame, overlay, h)
        whole = cv2.warpPerspective(overlay.bgra, h, FRAME[::-1])[..., 3]
        assert output.shape == frame.shape
        assert np.array_equal(output[whole == 0], frame[whole == 0])
        assert (output != frame).any() == whole.any()


def track(smoother, corners, fps=30):
    return np.array([smoother.update(c, i / fps) for i, c in enumerate(corners)])


def test_smoothing_reduces_jitter_of_a_still_page():
    corners = camera_view(grid_corners(SHAPE, P), 15, 25)
    noisy = corners + np.random.default_rng(1).normal(0, 0.7, (300, 4, 2))
    smooth = track(PoseSmoother(), noisy)
    jitter = [np.diff(v[30:], axis=0).std() for v in (noisy, smooth)]
    assert jitter[1] < jitter[0] / 3
    assert np.abs(smooth[30:].mean(axis=0) - corners).max() < 0.3


@pytest.mark.parametrize("speed", [60, 400, 2000])
def test_smoothing_lag_is_bounded_during_motion(speed):
    corners = camera_view(grid_corners(SHAPE, P))
    moving = corners + np.arange(60)[:, None, None] * (speed / 30, 0)
    lag = np.linalg.norm(track(PoseSmoother(), moving) - moving, axis=2)
    assert lag.max() <= SmootherConfig().max_lag_px + 1e-6


def test_smoother_starts_fresh_after_reset_or_gap():
    corners = camera_view(grid_corners(SHAPE, P))
    smoother = PoseSmoother()
    assert np.array_equal(smoother.update(corners, 0), corners)
    assert not np.array_equal(smoother.update(corners + 2, 0.03), corners + 2)
    assert np.array_equal(smoother.update(corners + 9, 5), corners + 9)
    smoother.reset()
    assert np.array_equal(smoother.update(corners, 1), corners)
    smoother.update(corners, 1)  # equal timestamps happen with coarse clocks
    with pytest.raises(ValueError):
        smoother.update(corners, 0.5)
    with pytest.raises(ValueError):
        smoother.update(corners * np.nan, 2)
    with pytest.raises(ValueError):
        SmootherConfig(min_cutoff=0)
