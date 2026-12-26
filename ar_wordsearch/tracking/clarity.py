"""Reference-free evidence of a readable, unobstructed grid; not OCR."""

from dataclasses import dataclass

import cv2
import numpy as np

from .models import GrayImage, Points


@dataclass(frozen=True)
class ClarityConfig:
    """Provisional thresholds for normalized dark text on a light grid."""

    min_contrast: float = 24.0
    min_ink_fraction: float = 0.018
    max_ink_fraction: float = 0.48
    interior_fraction: float = 0.08
    min_projected_cell_px: float = 12.0
    stable_observations: int = 3

    def __post_init__(self) -> None:
        if not 0 < self.min_contrast <= 255 or self.min_projected_cell_px <= 0:
            raise ValueError("Invalid clarity contrast or cell size")
        if not 0 < self.min_ink_fraction < self.max_ink_fraction < 1:
            raise ValueError("Invalid ink range")
        if not 0 <= self.interior_fraction < 0.25 or self.stable_observations < 1:
            raise ValueError("Invalid clarity temporal settings")


@dataclass(frozen=True)
class ClarityObservation:
    """Per-cell evidence and conservative readiness, not a guarantee of visibility."""

    plausible: np.ndarray
    contrast: np.ndarray
    ink_fraction: np.ndarray
    full_grid_visible: bool
    min_cell_px: float
    ready: bool


def measure_cells(
    grid: GrayImage, shape: tuple[int, int], config: ClarityConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assess interior contrast and dark foreground occupancy for each cell."""
    rows, cols = shape
    if grid.ndim != 2 or grid.dtype != np.uint8 or min(rows, cols) < 1:
        raise ValueError("Invalid canonical grid")
    h, w = grid.shape
    if h % rows or w % cols or min(h // rows, w // cols) < 8:
        raise ValueError("Invalid cell geometry")
    ch, cw = h // rows, w // cols
    dy, dx = round(ch * config.interior_fraction), round(cw * config.interior_fraction)
    blocks = grid.reshape(rows, ch, cols, cw).transpose(0, 2, 1, 3)
    interior = blocks[:, :, dy : ch - dy, dx : cw - dx].reshape(rows, cols, -1)
    low, high = np.percentile(interior, [1, 90], axis=-1)
    contrast = high - low
    threshold = high - np.maximum(12.0, 0.35 * contrast)
    ink = (interior < threshold[..., None]).mean(axis=-1)
    plausible = (
        (contrast >= config.min_contrast)
        & (ink >= config.min_ink_fraction)
        & (ink <= config.max_ink_fraction)
    )
    return plausible, contrast, ink


def projected_cell_size(corners: Points, shape: tuple[int, int]) -> float:
    """Conservative minimum projected cell edge across the planar grid."""
    rows, cols = shape
    source = np.array([[0, 0], [cols, 0], [cols, rows], [0, rows]], np.float32)
    transform = cv2.getPerspectiveTransform(source, corners.astype(np.float32))
    xs, ys = np.meshgrid(np.arange(cols + 1), np.arange(rows + 1))
    lattice = np.stack((xs, ys), axis=-1).astype(np.float32)
    projected = cv2.perspectiveTransform(lattice.reshape(-1, 1, 2), transform)
    projected = projected.reshape(rows + 1, cols + 1, 2)
    horizontal = np.linalg.norm(np.diff(projected, axis=1), axis=2)
    vertical = np.linalg.norm(np.diff(projected, axis=0), axis=2)
    return float(min(horizontal.min(), vertical.min()))


class ClearGridGate:
    """Require consecutive stable, full-frame, text-like cell observations.

    A texture that resembles a letter can fool this reference-free heuristic.
    The session additionally requires independent valid reader evidence and voting.
    """

    def __init__(self, config: ClarityConfig | None = None) -> None:
        self.config = config or ClarityConfig()
        self.reset()

    def reset(self) -> None:
        self._count = 0
        self._shape: tuple[int, int] | None = None

    def update(
        self,
        grid: GrayImage,
        shape: tuple[int, int],
        corners: Points,
        frame_shape: tuple[int, int],
        *,
        stable: bool,
    ) -> ClarityObservation:
        cfg = self.config
        plausible, contrast, ink = measure_cells(grid, shape, cfg)
        height, width = frame_shape
        valid = corners.shape == (4, 2) and np.isfinite(corners).all()
        full = bool(
            valid
            and np.all(corners[:, 0] >= 0)
            and np.all(corners[:, 0] <= width - 1)
            and np.all(corners[:, 1] >= 0)
            and np.all(corners[:, 1] <= height - 1)
        )
        size = projected_cell_size(corners, shape) if full else 0.0
        if shape != self._shape:
            self.reset()
            self._shape = shape
        eligible = stable and full and size >= cfg.min_projected_cell_px and plausible.all()
        self._count = min(self._count + 1, cfg.stable_observations) if eligible else 0
        return ClarityObservation(
            plausible, contrast, ink, full, size, self._count >= cfg.stable_observations
        )
