"""ORB keyframe re-anchoring for large motion; classical CV, no detector."""

from dataclasses import dataclass

import cv2
import numpy as np

from .config import TrackingConfig
from .models import Correspondences, GrayImage, Matrix, Points, PoseEstimate
from .pose import estimate_pose, project_points


@dataclass(frozen=True)
class KeyframeConfig:
    max_features: int = 1400
    ratio: float = 0.75
    min_matches: int = 18
    min_patch_correlation: float = 0.58
    min_patch_agreement: float = 0.60
    patch_side: int = 160
    check_interval: int = 15
    correction_px: float = 2.0

    def __post_init__(self) -> None:
        if self.max_features < self.min_matches or self.min_matches < 12:
            raise ValueError("Invalid keyframe feature count")
        if not 0 < self.ratio < 1 or not 0 < self.min_patch_agreement <= 1:
            raise ValueError("Invalid matching thresholds")
        if not 0 < self.min_patch_correlation <= 1:
            raise ValueError("Invalid patch correlation")
        if self.patch_side < 32 or self.patch_side % 4 or self.check_interval < 1:
            raise ValueError("Invalid keyframe verification settings")
        if self.correction_px <= 0:
            raise ValueError("Invalid correction threshold")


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
        self._reference: GrayImage | None = None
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
        mask = np.zeros_like(frame)
        cv2.fillConvexPoly(mask, np.rint(corners_f).astype(np.int32), 255)
        keypoints, descriptors = self._orb.detectAndCompute(frame, mask)
        if descriptors is None or len(keypoints) < self.config.min_matches:
            return
        points = np.asarray([point.pt for point in keypoints], dtype=np.float32)
        self._anchors = project_points(np.linalg.inv(h_g2f), points)
        self._descriptors = descriptors
        self._reference = self._patch(frame, corners_f)
        self._corners_g = corners_g.copy()

    @staticmethod
    def _ratio_matches(matches: list, ratio: float) -> dict[int, int]:
        return {
            pair[0].queryIdx: pair[0].trainIdx
            for pair in matches
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
        }

    def _appearance_valid(self, frame: GrayImage, corners: Points) -> bool:
        if self._reference is None:
            return False
        side = self.config.patch_side
        block = side // 4

        def blocks(image: GrayImage) -> np.ndarray:
            result = image.reshape(4, block, 4, block).transpose(0, 2, 1, 3)
            result = result.reshape(16, -1).astype(np.float32)
            return result - result.mean(axis=1, keepdims=True)

        a, b = blocks(self._reference), blocks(self._patch(frame, corners))
        norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        correlation = (a * b).sum(axis=1) / np.maximum(norm, 1e-6)
        return bool(
            np.mean(correlation >= self.config.min_patch_correlation)
            >= self.config.min_patch_agreement
        )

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
        forward = self._ratio_matches(self._matcher.knnMatch(self._descriptors, descriptors, k=2), ratio)
        backward = self._ratio_matches(self._matcher.knnMatch(descriptors, self._descriptors, k=2), ratio)
        matches = [(a, b) for a, b in forward.items() if backward.get(b) == a]
        if len(matches) < self.config.min_matches:
            return PoseEstimate.failure("too_few_keyframe_matches")
        anchors = self._anchors[[a for a, _ in matches]]
        points = np.asarray([keypoints[b].pt for _, b in matches], dtype=np.float32)
        pose, _ = estimate_pose(
            Correspondences(anchors, points), self._corners_g,
            previous_corners, frame.shape, tracking,
        )
        if not pose.valid or pose.corners_f is None:
            return pose
        if not self._appearance_valid(frame, pose.corners_f):
            return PoseEstimate.failure("keyframe_appearance_mismatch")
        return pose
