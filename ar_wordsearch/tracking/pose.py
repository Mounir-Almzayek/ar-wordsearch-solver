"""Planar geometry and robust pose fitting, independent of tracker state."""

import cv2
import numpy as np

from .config import TrackingConfig
from .models import Correspondences, Matrix, Points, PoseEstimate


def project_points(matrix: Matrix, points: Points) -> Points:
    """Project Nx2 points; reject nonfinite values and a near-zero denominator."""
    matrix = np.asarray(matrix, dtype=np.float64)
    points = np.asarray(points, dtype=np.float32)
    if matrix.shape != (3, 3) or points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Expected 3x3 matrix and Nx2 points")
    if not np.isfinite(matrix).all() or not np.isfinite(points).all():
        raise ValueError("Nonfinite projection")
    scale = np.linalg.norm(matrix)
    if scale == 0 or np.linalg.matrix_rank(matrix) != 3:
        raise ValueError("Singular homography")
    homogeneous = np.column_stack((points, np.ones(len(points))))
    projected = homogeneous @ (matrix / scale).T
    if np.any(np.abs(projected[:, 2]) < 1e-10):
        raise ValueError("Point projects to infinity")
    result = projected[:, :2] / projected[:, 2:3]
    if not np.isfinite(result).all() or np.max(np.abs(result), initial=0) > 1e8:
        raise ValueError("Unbounded projection")
    return result.astype(np.float32)


def quad_area(corners: Points) -> float:
    return float(cv2.contourArea(corners.astype(np.float32), oriented=True))


def valid_quad(corners: Points, frame_shape: tuple[int, int], cfg: TrackingConfig) -> bool:
    """Require a convex nondegenerate quad with sufficient visible area."""
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        return False
    area = abs(quad_area(corners))
    if area < cfg.min_quad_area or not cv2.isContourConvex(corners):
        return False
    height, width = frame_shape
    bounds = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    visible, _ = cv2.intersectConvexConvex(corners, bounds)
    return float(visible) / area >= cfg.min_visible_fraction


def estimate_pose(
    pairs: Correspondences,
    corners_g: Points,
    previous_corners: Points,
    frame_shape: tuple[int, int],
    cfg: TrackingConfig,
) -> tuple[PoseEstimate, np.ndarray]:
    """Fit G→F directly from anchored points; return pose and inlier mask."""
    count = len(pairs.grid)
    empty = np.zeros(count, dtype=bool)
    if count < cfg.min_points or len(pairs.frame) != count:
        return PoseEstimate.failure("too_few_points"), empty
    if not np.isfinite(pairs.grid).all() or not np.isfinite(pairs.frame).all():
        return PoseEstimate.failure("nonfinite_points"), empty
    try:
        matrix, mask = cv2.findHomography(pairs.grid, pairs.frame, cv2.RANSAC, cfg.ransac_px)
        if matrix is None or mask is None:
            return PoseEstimate.failure("homography_failed"), empty
        inliers = mask.ravel().astype(bool)
        n = int(inliers.sum())
        ratio = n / count
        if n < cfg.min_points or ratio < cfg.min_inlier_ratio:
            return PoseEstimate.failure("insufficient_inliers"), empty
        source_area = abs(quad_area(corners_g))
        if source_area <= 0:
            return PoseEstimate.failure("invalid_grid"), empty
        hull = cv2.convexHull(pairs.grid[inliers])
        coverage = float(cv2.contourArea(hull)) / source_area
        if coverage < cfg.min_coverage:
            return PoseEstimate.failure("poor_spatial_coverage"), empty
        # A projective horizon inside a convex grid makes its interior invalid.
        w = corners_g @ matrix[2, :2] + matrix[2, 2]
        if not (np.all(w > 0) or np.all(w < 0)):
            return PoseEstimate.failure("projective_horizon"), empty
        corners = project_points(matrix, corners_g)
        projected = project_points(matrix, pairs.grid[inliers])
        error = float(np.median(np.linalg.norm(projected - pairs.frame[inliers], axis=1)))
        if error > cfg.max_median_error_px:
            return PoseEstimate.failure("high_reprojection_error"), empty
        if not valid_quad(corners, frame_shape, cfg):
            return PoseEstimate.failure("invalid_projected_quad"), empty
        old_area, new_area = quad_area(previous_corners), quad_area(corners)
        if old_area * new_area <= 0:
            return PoseEstimate.failure("winding_changed"), empty
        area_ratio = abs(new_area / old_area)
        if not 1 / cfg.max_area_ratio <= area_ratio <= cfg.max_area_ratio:
            return PoseEstimate.failure("area_jump"), empty
        return PoseEstimate(True, matrix, corners, n, ratio, error, coverage), inliers
    except (cv2.error, ValueError, np.linalg.LinAlgError):
        return PoseEstimate.failure("geometry_error"), empty
