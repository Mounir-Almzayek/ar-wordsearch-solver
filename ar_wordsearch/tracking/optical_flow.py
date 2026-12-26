"""Sparse LK tracking with grid-anchored correspondences and safe invalidation."""

import cv2
import numpy as np

from .config import TrackingConfig
from .keyframe import KeyframeConfig, KeyframeRecovery
from .models import Correspondences, GrayImage, Matrix, Points, PoseEstimate
from .pose import estimate_pose, project_points, quad_area, valid_quad


def _check_gray(image: GrayImage) -> None:
    if image.ndim != 2 or image.dtype != np.uint8 or min(image.shape) < 2:
        raise ValueError("Expected a nonempty uint8 grayscale frame")


def _seed_points(
    gray: GrayImage, corners: Points, cfg: TrackingConfig, verified: GrayImage | None = None
) -> Points:
    """Select features in spatial tiles, restricted to the visible polygon."""
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 255)
    if verified is not None:
        mask &= verified
    x, y, width, height = cv2.boundingRect(corners)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + width, gray.shape[1]), min(y + height, gray.shape[0])
    xs = np.linspace(x0, x1, cfg.seed_tiles + 1, dtype=int)
    ys = np.linspace(y0, y1, cfg.seed_tiles + 1, dtype=int)
    points = []
    per_tile = max(1, cfg.max_points // cfg.seed_tiles**2)
    for top, bottom in zip(ys[:-1], ys[1:]):
        for left, right in zip(xs[:-1], xs[1:]):
            if bottom - top < 3 or right - left < 3:
                continue
            roi = gray[top:bottom, left:right]
            found = cv2.goodFeaturesToTrack(
                roi,
                maxCorners=per_tile,
                qualityLevel=cfg.feature_quality,
                minDistance=cfg.feature_spacing,
                mask=mask[top:bottom, left:right],
            )
            if found is not None:
                points.append(found.reshape(-1, 2) + np.array([left, top], np.float32))
    if not points:
        return np.empty((0, 2), dtype=np.float32)
    return np.concatenate(points)[: cfg.max_points].astype(np.float32)


class OpticalFlowTracker:
    """Tracks one planar grid; initialize from a detector-supplied pose, not a detector."""

    def __init__(
        self, config: TrackingConfig | None = None, keyframe: KeyframeConfig | None = None
    ) -> None:
        self.config = config or TrackingConfig()
        self.keyframe = KeyframeRecovery(keyframe)
        self.reset()

    def reset(self) -> None:
        self._previous: GrayImage | None = None
        self._pairs: Correspondences | None = None
        self._corners_g: Points | None = None
        self._pose = PoseEstimate.failure("not_initialized")
        self.keyframe.reset()
        self._updates = 0
        self._anchor_corners: Points | None = None

    def initialize(self, gray: GrayImage, h_g2f: Matrix, corners_f: Points) -> PoseEstimate:
        """Seed from raw F corners and the supplied G→F homography."""
        self.reset()
        _check_gray(gray)
        corners = np.asarray(corners_f, dtype=np.float32).copy()
        try:
            if not valid_quad(corners, gray.shape, self.config):
                return PoseEstimate.failure("invalid_initial_quad")
            inverse = np.linalg.inv(np.asarray(h_g2f, dtype=np.float64))
            corners_g = project_points(inverse, corners)
            points = _seed_points(gray, corners, self.config)
            if len(points) < self.config.min_points:
                return PoseEstimate.failure("too_few_seed_points")
            grid = project_points(inverse, points)
            area = abs(quad_area(corners_g))
            if area <= 0:
                return PoseEstimate.failure("invalid_canonical_quad")
            coverage = float(cv2.contourArea(cv2.convexHull(grid))) / area
            if coverage < self.config.min_coverage:
                return PoseEstimate.failure("poor_seed_coverage")
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            return PoseEstimate.failure("initialization_failed")
        self._previous = gray.copy()
        self._corners_g = corners_g
        self._pairs = Correspondences(grid, points)
        self._pose = PoseEstimate(True, np.asarray(h_g2f, dtype=np.float64).copy(), corners)
        if self.config.use_keyframe:
            self.keyframe.initialize(gray, h_g2f, corners, corners_g)
            self._anchor_corners = corners.copy()
        return self._pose

    def _fail(self, reason: str) -> PoseEstimate:
        self.reset()
        return PoseEstimate.failure(reason)

    def update(self, gray: GrayImage) -> PoseEstimate:
        """Try LK first; recover against the original keyframe if needed."""
        _check_gray(gray)
        if self._previous is None or self._previous.shape != gray.shape:
            reason = "not_initialized" if self._previous is None else "frame_shape_changed"
            return self._fail(reason)
        previous_corners = self._pose.corners_f
        if previous_corners is None:
            return self._fail("missing_pose")
        pose = self._update_lk(gray)
        self._updates += 1
        appearance_ok = (
            pose.valid
            and pose.corners_f is not None
            and (
                not self.config.use_keyframe or self.keyframe.appearance_valid(gray, pose.corners_f)
            )
        )
        anchor_motion = 0.0
        if self._anchor_corners is not None and pose.corners_f is not None:
            anchor_motion = float(
                np.max(np.linalg.norm(pose.corners_f - self._anchor_corners, axis=1))
            )
        drift_check = (
            self._updates % self.keyframe.config.check_interval == 0
            and anchor_motion >= self.keyframe.config.anchor_motion_px
        )
        if self.config.use_keyframe and (not appearance_ok or drift_check):
            recovered = self.keyframe.recover(gray, previous_corners, self.config)
            if recovered.valid and recovered.corners_f is not None:
                correction = (
                    not appearance_ok
                    or pose.corners_f is None
                    or float(np.max(np.linalg.norm(pose.corners_f - recovered.corners_f, axis=1)))
                    > self.keyframe.config.correction_px
                )
                if correction and self._adopt_recovery(gray, recovered):
                    return recovered
                if not correction:
                    self._anchor_corners = recovered.corners_f.copy()
            if not appearance_ok and pose.valid:
                reoriented = self.keyframe.correct_orientation(gray, pose)
                if reoriented.valid and self._adopt_recovery(gray, reoriented):
                    return reoriented
        if not pose.valid:
            return self._fail(pose.reason)
        if not appearance_ok:
            return self._fail("tracked_appearance_mismatch")
        self._renew_points(gray, pose)
        return pose

    def _renew_points(self, gray: GrayImage, pose: PoseEstimate) -> None:
        """Renew sparse/clustered support only after independently verified appearance."""
        if not self.config.use_keyframe or self._pairs is None:
            return
        cfg = self.config
        if len(self._pairs.frame) >= cfg.reseed_below and pose.coverage >= 2 * cfg.min_coverage:
            return
        try:
            verified = self.keyframe.verified_feature_mask(gray, pose.corners_f)
            if verified is None:
                return
            points = _seed_points(gray, pose.corners_f, cfg, verified)
            if len(points) < cfg.min_points:
                return
            anchored = project_points(np.linalg.inv(pose.h_g2f), points)
            area = abs(quad_area(self._corners_g))
            coverage = float(cv2.contourArea(cv2.convexHull(anchored))) / area
            # Do not trade robust existing coverage for a larger but clustered set.
            if coverage < max(cfg.min_coverage, pose.coverage * 0.95):
                return
            if len(points) <= len(self._pairs.frame) and coverage <= pose.coverage:
                return
            self._pairs = Correspondences(anchored, points)
        except (ValueError, cv2.error, np.linalg.LinAlgError, ZeroDivisionError):
            return

    def _adopt_recovery(self, gray: GrayImage, pose: PoseEstimate) -> bool:
        """Re-seed in the verified pose while preserving original keyframe anchors."""
        points = _seed_points(gray, pose.corners_f, self.config)
        if len(points) < self.config.min_points:
            return False
        grid = project_points(np.linalg.inv(pose.h_g2f), points)
        area = abs(quad_area(self._corners_g))
        coverage = float(cv2.contourArea(cv2.convexHull(grid))) / area
        if coverage < self.config.min_coverage:
            return False
        self._pairs = Correspondences(grid, points)
        self._previous = gray.copy()
        self._pose = pose
        self._anchor_corners = pose.corners_f.copy()
        return True

    def _update_lk(self, gray: GrayImage) -> PoseEstimate:
        """Fit current correspondences without destroying the recovery keyframe."""
        previous, pairs = self._previous, self._pairs
        if previous is None or pairs is None or self._corners_g is None:
            return PoseEstimate.failure("not_initialized")
        if previous.shape != gray.shape:
            return PoseEstimate.failure("frame_shape_changed")
        previous_corners = self._pose.corners_f
        if previous_corners is None:
            return PoseEstimate.failure("missing_pose")
        cfg = self.config
        options = dict(winSize=(cfg.lk_window, cfg.lk_window), maxLevel=cfg.lk_levels)
        try:
            forward, status, _ = cv2.calcOpticalFlowPyrLK(
                previous, gray, pairs.frame.reshape(-1, 1, 2), None, **options
            )
            if forward is None or status is None:
                return PoseEstimate.failure("forward_flow_failed")
            forward = forward.reshape(-1, 2)
            keep = status.ravel().astype(bool) & np.isfinite(forward).all(axis=1)
            if int(keep.sum()) < cfg.min_points:
                return PoseEstimate.failure("too_few_forward_points")
            candidates = forward[keep]
            backward, back_status, _ = cv2.calcOpticalFlowPyrLK(
                gray, previous, candidates.reshape(-1, 1, 2), None, **options
            )
            if backward is None or back_status is None:
                return PoseEstimate.failure("backward_flow_failed")
            error = np.linalg.norm(backward.reshape(-1, 2) - pairs.frame[keep], axis=1)
            good = back_status.ravel().astype(bool) & (error <= cfg.forward_backward_px)
            good &= (candidates[:, 0] >= 0) & (candidates[:, 0] < gray.shape[1])
            good &= (candidates[:, 1] >= 0) & (candidates[:, 1] < gray.shape[0])
            tracked = Correspondences(pairs.grid[keep][good], candidates[good])
            pose, inliers = estimate_pose(
                tracked, self._corners_g, previous_corners, gray.shape, cfg
            )
            if not pose.valid:
                return PoseEstimate.failure(pose.reason)
            self._pairs = Correspondences(tracked.grid[inliers], tracked.frame[inliers])
            self._previous = gray.copy()
            self._pose = pose
            return pose
        except (cv2.error, ValueError):
            return PoseEstimate.failure("optical_flow_error")

    @property
    def needs_refresh(self) -> bool:
        """Request a detector refresh rather than blindly reseed on occluders."""
        if self._pairs is None or len(self._pairs.frame) < self.config.reseed_below:
            return True
        return 0 < self._pose.coverage < 2 * self.config.min_coverage
