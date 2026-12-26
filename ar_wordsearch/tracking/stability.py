"""Reading eligibility, independent of the recognition implementation."""

from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np

from .config import StabilityConfig
from .models import GrayImage, Points


@dataclass(frozen=True)
class StabilityObservation:
    stable: bool
    sharpness: float
    motion_px: float | None
    stable_count: int


class StabilityGate:
    """Require a consecutive run of sharp, low-motion observations."""

    def __init__(self, config: StabilityConfig | None = None) -> None:
        self.config = config or StabilityConfig()
        self.reset()

    def reset(self) -> None:
        self._previous: Points | None = None
        self._timestamp: float | None = None
        self._count = 0
        self._stable = False
        self._sharpness_baseline: float | None = None

    def update(
        self, gray_roi: GrayImage, corners_f: Points | None, *, timestamp: float | None = None
    ) -> StabilityObservation:
        """Use a native-resolution grayscale grid ROI; corner motion is in raw F."""
        if corners_f is None:
            self.reset()
            return StabilityObservation(False, 0.0, None, 0)
        if gray_roi.ndim != 2 or gray_roi.dtype != np.uint8 or min(gray_roi.shape) < 3:
            raise ValueError("Invalid grayscale quality ROI")
        corners = np.asarray(corners_f, dtype=np.float32)
        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            self.reset()
            return StabilityObservation(False, 0.0, None, 0)
        sharpness = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())
        motion = (
            None
            if self._previous is None
            else float(np.max(np.linalg.norm(corners - self._previous, axis=1)))
        )
        # Normalize displacement to the configured reference frame rate.
        # A long gap is not evidence of stillness, and must restart the gate.
        scale = 1.0
        if timestamp is not None:
            if not isfinite(timestamp):
                raise ValueError("Expected finite frame timestamp")
            if self._timestamp is not None:
                elapsed = timestamp - self._timestamp
                if elapsed <= 0 or elapsed > 0.25:
                    self._count = 0
                    self._stable = False
                    motion = None
                else:
                    scale = min(
                        self.config.max_motion_scale,
                        max(0.5, elapsed * self.config.motion_reference_fps),
                    )
        self._timestamp = timestamp
        self._previous = corners.copy()
        cfg = self.config
        threshold = cfg.exit_motion_px if self._stable else cfg.enter_motion_px
        floor = cfg.min_laplacian_variance
        if self._sharpness_baseline is not None:
            floor = max(floor, self._sharpness_baseline * cfg.min_relative_sharpness)
        if sharpness >= floor and motion is not None and motion <= threshold * scale:
            self._count = min(self._count + 1, cfg.stable_frames)
        else:
            self._count = 0
        self._stable = self._count >= cfg.stable_frames
        if self._stable:
            if self._sharpness_baseline is None:
                self._sharpness_baseline = sharpness
            else:
                rate = cfg.sharpness_update_rate
                self._sharpness_baseline += rate * (sharpness - self._sharpness_baseline)
        return StabilityObservation(self._stable, sharpness, motion, self._count)
