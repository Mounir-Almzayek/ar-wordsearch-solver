"""Pose smoothing and projection of the canonical layer onto the camera frame.

Homographies are G→F and use raster coordinates: integer values are pixel centers.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import pi

import cv2
import numpy as np

from .canvas import Overlay


def grid_corners(shape: tuple[int, int], cell_px: int) -> np.ndarray:
    """Outer cell boundary corners TL, TR, BR, BL as float64 [4,2] in raster G."""
    height, width = shape[0] * cell_px, shape[1] * cell_px
    return np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float64) - 0.5


def project_corners(
    h_g2f: np.ndarray | None, shape: tuple[int, int], cell_px: int
) -> np.ndarray | None:
    """Return the grid corners in F, or None when the pose cannot be drawn."""
    if h_g2f is None:
        return None
    matrix = np.asarray(h_g2f, np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("Expected a 3x3 homography")
    norm = np.linalg.norm(matrix)
    if not np.isfinite(norm) or norm == 0:
        return None
    points = np.column_stack((grid_corners(shape, cell_px), np.ones(4))) @ (matrix / norm).T
    w = points[:, 2]
    # A sign change means that the camera horizon crosses the grid.
    if np.abs(w).min() < 1e-10 or not (np.all(w > 0) or np.all(w < 0)):
        return None
    corners = points[:, :2] / w[:, None]
    quad = corners.astype(np.float32)
    if not np.isfinite(quad).all() or np.abs(quad).max() > 1e6:
        return None
    if cv2.contourArea(quad) < 1 or not cv2.isContourConvex(quad):
        return None
    return corners


def corner_errors(
    h_g2f: np.ndarray, reference_f: np.ndarray, shape: tuple[int, int], cell_px: int
) -> np.ndarray:
    """Distance in pixels at each corner from an independently measured reference."""
    corners = project_corners(h_g2f, shape, cell_px)
    reference = np.asarray(reference_f, np.float64)
    if corners is None or reference.shape != (4, 2):
        raise ValueError("Expected a valid pose and four reference corners")
    return np.linalg.norm(corners - reference, axis=1)


@dataclass(frozen=True)
class SmootherConfig:
    """Cutoffs are in Hz, gain in Hz per px/s and max_lag_px in frame pixels."""

    min_cutoff: float = 1.0
    gain: float = 0.08
    speed_cutoff: float = 1.0
    max_lag_px: float = 3.0
    max_gap_s: float = 0.5

    def __post_init__(self) -> None:
        if min(self.min_cutoff, self.speed_cutoff, self.max_gap_s) <= 0:
            raise ValueError("Expected positive cutoffs and gap")
        if min(self.gain, self.max_lag_px) < 0:
            raise ValueError("Expected nonnegative gain and lag")


def _blend(cutoff: float, dt: float) -> float:
    """Weight of a new sample in a first-order low-pass filter."""
    return dt / (dt + 1 / (2 * pi * cutoff))


class PoseSmoother:
    """One Euro filter on the four corners: strong when still, light when moving.

    Corners are averaged instead of matrix entries, which have no common scale.
    All corners share one weight, so the smoothed shape stays consistent.
    """

    def __init__(self, config: SmootherConfig = SmootherConfig()) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self._time: float | None = None
        self._raw = self._smooth = self._velocity = np.zeros((4, 2))

    def update(self, corners_f: np.ndarray, timestamp: float) -> np.ndarray:
        """Return smoothed float64 [4,2] corners. Timestamps are monotonic seconds."""
        raw = np.array(corners_f, np.float64)
        if raw.shape != (4, 2) or not np.isfinite(raw).all():
            raise ValueError("Expected four finite corners")
        cfg = self.config
        if self._time is not None and timestamp < self._time:
            raise ValueError("Timestamps must not decrease")
        if self._time is None or timestamp - self._time > cfg.max_gap_s:
            self._smooth, self._velocity = raw, np.zeros((4, 2))
        else:
            dt = max(timestamp - self._time, 1e-3)
            weight = _blend(cfg.speed_cutoff, dt)
            self._velocity = self._velocity + weight * ((raw - self._raw) / dt - self._velocity)
            speed = float(np.linalg.norm(self._velocity, axis=1).max())
            weight = _blend(cfg.min_cutoff + cfg.gain * speed, dt)
            offset = (1 - weight) * (self._smooth - raw)
            lag = float(np.linalg.norm(offset, axis=1).max())
            if lag > cfg.max_lag_px:
                offset *= cfg.max_lag_px / lag
            self._smooth = raw + offset
        self._time, self._raw = timestamp, raw
        return self._smooth.copy()


def pose_from_corners(corners_f: np.ndarray, shape: tuple[int, int], cell_px: int) -> np.ndarray:
    """Exact G→F homography through the four corners."""
    source = grid_corners(shape, cell_px).astype(np.float32)
    return cv2.getPerspectiveTransform(source, np.asarray(corners_f, np.float32))


def composite(
    frame: np.ndarray,
    overlay: Overlay,
    h_g2f: np.ndarray,
    occluded: np.ndarray | None = None,
    curve: Callable[[np.ndarray, tuple[int, int]], np.ndarray] | None = None,
) -> np.ndarray:
    """Return a copy of the BGR frame with the layer drawn, except on occluded pixels.

    occluded is bool [R*p, C*p] in G. curve bends the projected layer with the paper.
    Only the region around the grid is processed.
    """
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected uint8 BGR frame")
    layer = overlay.bgra
    if occluded is not None:
        if occluded.shape != layer.shape[:2] or occluded.dtype != bool:
            raise ValueError("Expected a bool mask matching the canonical grid")
        layer = cv2.bitwise_and(layer, layer, mask=(~occluded).astype(np.uint8))
    corners = project_corners(h_g2f, overlay.shape, overlay.cell_px)
    if corners is None:
        raise ValueError("Pose cannot be drawn")
    output = frame.copy()
    limit = frame.shape[1], frame.shape[0]
    x0, y0 = (int(v) for v in np.clip(np.floor(corners.min(axis=0)) - 1, 0, limit))
    x1, y1 = (int(v) for v in np.clip(np.ceil(corners.max(axis=0)) + 2, 0, limit))
    if curve is not None:  # bent strokes can leave the box of the flat page
        room = max(x1 - x0, y1 - y0) // 6
        x0, y0 = max(0, x0 - room), max(0, y0 - room)
        x1, y1 = min(limit[0], x1 + room), min(limit[1], y1 + room)
    if x1 <= x0 or y1 <= y0:
        return output
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    warped = cv2.warpPerspective(layer, shift @ h_g2f, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    if curve is not None:
        warped = curve(warped, (x0, y0))
    # Integer arithmetic is about ten times faster than float at 720p.
    clear = cv2.bitwise_not(cv2.extractChannel(warped, 3))
    region = output[y0:y1, x0:x1]
    dimmed = cv2.multiply(region, cv2.merge((clear, clear, clear)), scale=1 / 255)
    output[y0:y1, x0:x1] = cv2.add(dimmed, cv2.cvtColor(warped, cv2.COLOR_BGRA2BGR))
    return output
