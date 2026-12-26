"""ORB keyframe re-anchoring for large motion; classical CV, no detector."""

from dataclasses import dataclass

import cv2
import numpy as np

from .config import TrackingConfig
from .models import Correspondences, GrayImage, Matrix, Points, PoseEstimate
from .pose import estimate_pose, project_points


@dataclass(frozen=True)
class KeyframeConfig:
    max_features: int = 1800
    ratio: float = 0.80
    min_matches: int = 18
    min_patch_correlation: float = 0.48
    min_patch_agreement: float = 0.60
    patch_side: int = 256
    orientation_agreement: float = 0.80
    orientation_margin: float = 0.20
    check_interval: int = 15
    correction_px: float = 2.0
    anchor_motion_px: float = 8.0

    def __post_init__(self) -> None:
        if self.max_features < self.min_matches or self.min_matches < 12:
            raise ValueError("Invalid keyframe feature count")
        if not 0 < self.ratio < 1 or not 0 < self.min_patch_agreement <= 1:
            raise ValueError("Invalid matching thresholds")
        if not 0 < self.min_patch_correlation <= 1:
            raise ValueError("Invalid patch correlation")
        if self.patch_side < 32 or self.patch_side % 8 or self.check_interval < 1:
            raise ValueError("Invalid keyframe verification settings")
        if min(self.correction_px, self.anchor_motion_px) <= 0:
            raise ValueError("Invalid correction threshold")
        if not self.min_patch_agreement <= self.orientation_agreement <= 1:
            raise ValueError("Invalid orientation agreement")
        if not 0 < self.orientation_margin < 1:
            raise ValueError("Invalid orientation margin")


class KeyframeRecovery:
    """Match the same anchored texture and independently verify the warped appearance."""

    def __init__(self, config: KeyframeConfig | None = None) -> None:
        self.config = config or KeyframeConfig()
        self._orb = cv2.ORB_create(nfeatures=self.config.max_features, fastThreshold=12)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reset()

    def reset(self) -> None:
        self._anchors: Points | None = None
        self._descriptors: np.ndarray | None = None
        self._reference_structure: np.ndarray | None = None
        self._corners_g: Points | None = None

    def _patch(self, frame: GrayImage, corners: Points) -> GrayImage:
        side = self.config.patch_side
        destination = np.array(
            [[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]], np.float32
        )
        transform = cv2.getPerspectiveTransform(corners.astype(np.float32), destination)
        return cv2.warpPerspective(frame, transform, (side, side))

    def initialize(
        self, frame: GrayImage, h_g2f: Matrix, corners_f: Points, corners_g: Points
    ) -> None:
        self.reset()
        self._reference_structure = self._structure(self._patch(frame, corners_f))
        self._corners_g = corners_g.copy()
        mask = np.zeros_like(frame)
        cv2.fillConvexPoly(mask, np.rint(corners_f).astype(np.int32), 255)
        keypoints, descriptors = self._orb.detectAndCompute(frame, mask)
        if descriptors is None or len(keypoints) < self.config.min_matches:
            return
        points = np.asarray([point.pt for point in keypoints], dtype=np.float32)
        self._anchors = project_points(np.linalg.inv(h_g2f), points)
        self._descriptors = descriptors

    @staticmethod
    def _ratio_matches(matches: list, ratio: float) -> dict[int, int]:
        return {
            pair[0].queryIdx: pair[0].trainIdx
            for pair in matches
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
        }

    def _structure(self, image: GrayImage) -> np.ndarray:
        side = self.config.patch_side
        block = side // 8
        gray = image.astype(np.float32)
        detail = gray - cv2.GaussianBlur(gray, (0, 0), side / 160)
        result = detail.reshape(8, block, 8, block).transpose(0, 2, 1, 3)
        result = result.reshape(64, -1)
        return result - result.mean(axis=1, keepdims=True)

    def _appearance_blocks(
        self, frame: GrayImage, corners: Points
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return patch matches and informative reference blocks (8 by 8)."""
        if self._reference_structure is None:
            blank = np.zeros(64, bool)
            return blank, blank
        a = self._reference_structure
        b = self._structure(self._patch(frame, corners))
        norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        correlation = (a * b).sum(axis=1) / np.maximum(norm, 1e-6)
        informative = np.linalg.norm(a, axis=1) > 1e-3
        return correlation >= self.config.min_patch_correlation, informative

    def appearance_score(self, frame: GrayImage, corners: Points) -> float:
        """Compare high-frequency structure instead of repeated low-frequency grid layout."""
        matches, informative = self._appearance_blocks(frame, corners)
        if informative.sum() < 8:
            return 0.0
        return float(np.mean(matches[informative]))

    def verified_feature_mask(self, frame: GrayImage, corners: Points) -> GrayImage | None:
        """Mask for reseeding only in reference-consistent, informative blocks."""
        matches, informative = self._appearance_blocks(frame, corners)
        if informative.sum() < 8 or matches[informative].mean() < self.config.orientation_agreement:
            return None
        side = self.config.patch_side
        patch = cv2.resize(
            ((matches & informative).reshape(8, 8) * 255).astype(np.uint8),
            (side, side),
            interpolation=cv2.INTER_NEAREST,
        )
        source = np.array([[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]], np.float32)
        h = cv2.getPerspectiveTransform(source, corners.astype(np.float32))
        mask = cv2.warpPerspective(patch, h, frame.shape[::-1], flags=cv2.INTER_NEAREST)
        return cv2.erode(mask, np.ones((5, 5), np.uint8))

    def appearance_valid(self, frame: GrayImage, corners: Points) -> bool:
        return (
            self._reference_structure is None
            or self.appearance_score(frame, corners) >= self.config.min_patch_agreement
        )

    def correct_orientation(self, frame: GrayImage, pose: PoseEstimate) -> PoseEstimate:
        """Reorient a good geometric quad only with unambiguous texture evidence."""
        if self._reference_structure is None or self._corners_g is None or pose.corners_f is None:
            return PoseEstimate.failure("no_orientation_reference")
        candidates = [np.roll(pose.corners_f, shift, axis=0) for shift in range(4)]
        scores = [self.appearance_score(frame, corners) for corners in candidates]
        order = np.argsort(scores)
        best, runner_up = int(order[-1]), int(order[-2])
        if (
            best == 0
            or scores[best] < self.config.orientation_agreement
            or scores[best] - scores[runner_up] < self.config.orientation_margin
        ):
            return PoseEstimate.failure("ambiguous_orientation")
        corners = candidates[best]
        matrix = cv2.getPerspectiveTransform(self._corners_g.astype(np.float32), corners)
        # The old correspondences do not support this orientation; do not invent inliers.
        return PoseEstimate(True, matrix, corners, reason="texture_orientation_reanchor")

    def recover(
        self, frame: GrayImage, previous_corners: Points, tracking: TrackingConfig
    ) -> PoseEstimate:
        """Reject ambiguous repeated-letter matches using mutual ratio and appearance."""
        if self._descriptors is None or self._anchors is None or self._corners_g is None:
            return PoseEstimate.failure("no_keyframe")
        keypoints, descriptors = self._orb.detectAndCompute(frame, None)
        if descriptors is None or len(keypoints) < self.config.min_matches:
            return PoseEstimate.failure("no_recovery_features")
        ratio = self.config.ratio
        forward = self._ratio_matches(
            self._matcher.knnMatch(self._descriptors, descriptors, k=2), ratio
        )
        backward = self._ratio_matches(
            self._matcher.knnMatch(descriptors, self._descriptors, k=2), ratio
        )
        matches = [(a, b) for a, b in forward.items() if backward.get(b) == a]
        if len(matches) < self.config.min_matches:
            return PoseEstimate.failure("too_few_keyframe_matches")
        anchors = self._anchors[[a for a, _ in matches]]
        points = np.asarray([keypoints[b].pt for _, b in matches], dtype=np.float32)
        pose, _ = estimate_pose(
            Correspondences(anchors, points),
            self._corners_g,
            previous_corners,
            frame.shape,
            tracking,
        )
        if not pose.valid or pose.corners_f is None:
            return pose
        if not self.appearance_valid(frame, pose.corners_f):
            return PoseEstimate.failure("keyframe_appearance_mismatch")
        return pose
