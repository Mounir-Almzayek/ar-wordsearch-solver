import numpy as np
import pytest

from ar_wordsearch.tracking.config import TrackingConfig
from ar_wordsearch.tracking.models import Correspondences
from ar_wordsearch.tracking.pose import estimate_pose, project_points


def test_project_round_trip():
    points = np.array([[0, 0], [100, 50], [20, 200]], np.float32)
    matrix = np.array([[1.1, 0.1, 30], [-0.05, 0.9, 20], [0.0002, 0.0001, 1]])
    restored = project_points(np.linalg.inv(matrix), project_points(matrix, points))
    np.testing.assert_allclose(restored, points, atol=1e-4)


@pytest.mark.parametrize("matrix", [np.zeros((3, 3)), np.full((3, 3), np.nan)])
def test_invalid_projection(matrix):
    with pytest.raises(ValueError):
        project_points(matrix, np.zeros((4, 2), np.float32))


def test_ransac_recovers_known_pose_with_outliers():
    rng = np.random.default_rng(42)
    corners = np.array([[0, 0], [200, 0], [200, 200], [0, 200]], np.float32)
    points = rng.uniform(10, 190, (100, 2)).astype(np.float32)
    truth = np.array([[1.02, 0.03, 30], [-0.02, 0.98, 25], [0.0001, 0.0002, 1]])
    expected = project_points(truth, corners)
    observed = project_points(truth, points)
    observed[:20] = rng.uniform(0, 400, (20, 2))
    pose, mask = estimate_pose(
        Correspondences(points, observed), corners, expected, (500, 500), TrackingConfig()
    )
    assert pose.valid, pose.reason
    assert mask.sum() >= 75
    np.testing.assert_allclose(pose.corners_f, expected, atol=0.1)


def test_clustered_points_rejected():
    corners = np.array([[0, 0], [200, 0], [200, 200], [0, 200]], np.float32)
    rng = np.random.default_rng(1)
    points = rng.uniform(10, 30, (30, 2)).astype(np.float32)
    pose, _ = estimate_pose(
        Correspondences(points, points), corners, corners, (300, 300), TrackingConfig()
    )
    assert not pose.valid
    assert pose.reason == "poor_spatial_coverage"
