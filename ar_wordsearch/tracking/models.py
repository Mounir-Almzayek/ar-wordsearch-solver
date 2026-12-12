"""T4-local value objects; shared team contracts are intentionally untouched."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

GrayImage = NDArray[np.uint8]
Points = NDArray[np.float32]
Matrix = NDArray[np.float64]


@dataclass(frozen=True)
class PoseEstimate:
    """Raw-frame pose of the canonical grid; invalid estimates have no matrix."""

    valid: bool
    h_g2f: Matrix | None = None
    corners_f: Points | None = None
    inlier_count: int = 0
    inlier_ratio: float = 0.0
    reprojection_error_px: float | None = None
    coverage: float = 0.0
    reason: str = ""

    @classmethod
    def failure(cls, reason: str) -> "PoseEstimate":
        return cls(valid=False, reason=reason)


@dataclass(frozen=True)
class Correspondences:
    """Aligned float32 [N,2] arrays in grid and raw-frame coordinates."""

    grid: Points
    frame: Points
