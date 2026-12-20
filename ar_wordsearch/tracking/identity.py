"""Temporal identity gate; never use geometry alone as proof of the same puzzle."""

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .models import GrayImage
from .photometry import cell_structure, normalized_difference


class IdentityStatus(str, Enum):
    SAME = "SAME"
    SUSPECT = "SUSPECT"
    CHANGED = "CHANGED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class IdentityConfig:
    cell_difference: float = 12.0
    changed_fraction: float = 0.18
    structure_correlation: float = 0.72
    min_structure_std: float = 8.0
    min_visible_fraction: float = 0.55
    confirmation_frames: int = 3

    def __post_init__(self) -> None:
        if self.cell_difference <= 0 or self.confirmation_frames < 1:
            raise ValueError("Invalid identity settings")
        if not 0 < self.structure_correlation < 1 or self.min_structure_std <= 0:
            raise ValueError("Invalid identity texture settings")
        if any(not 0 < x <= 1 for x in (self.changed_fraction, self.min_visible_fraction)):
            raise ValueError("Invalid identity fractions")


class IdentityGate:
    """Compare a stable canonical reference with periodically sampled current grids.

    Visual changes only mark suspicion. A sustained stable mismatch confirmed by
    independent content evidence (or verified dimension change) signals a swap.
    The controller must clear the reference, voter and cached solution on change.
    """

    def __init__(self, config: IdentityConfig | None = None) -> None:
        self.config = config or IdentityConfig()
        self.reset()

    def reset(self) -> None:
        self._reference: GrayImage | None = None
        self._shape: tuple[int, int] | None = None
        self._mismatches = 0

    def interrupt(self) -> None:
        """Break consecutive mismatch confirmation without dropping the reference."""
        self._mismatches = 0

    def set_reference(self, grid: GrayImage, shape: tuple[int, int]) -> None:
        """Caller guarantees a stable, clear, correctly oriented reference."""
        self._validate_grid(grid, shape)
        self._reference = grid.copy()
        self._shape = shape
        self._mismatches = 0

    @staticmethod
    def _validate_grid(grid: GrayImage, shape: tuple[int, int]) -> None:
        if (
            len(shape) != 2
            or min(shape) < 1
            or grid.ndim != 2
            or grid.dtype != np.uint8
            or min(grid.shape) < 8
            or grid.shape[0] % shape[0]
            or grid.shape[1] % shape[1]
        ):
            raise ValueError("Invalid canonical identity grid")

    def observe(
        self,
        grid: GrayImage,
        shape: tuple[int, int],
        visible: np.ndarray,
        *,
        stable: bool,
        content_mismatch: bool = False,
    ) -> IdentityStatus:
        """content_mismatch means independently supported, stable recognition evidence."""
        self._validate_grid(grid, shape)
        if visible.shape != shape:
            raise ValueError("Visibility shape mismatch")
        if self._reference is None or not stable:
            self._mismatches = 0
            return IdentityStatus.UNKNOWN
        cfg = self.config
        if float(visible.astype(bool).mean()) < cfg.min_visible_fraction:
            self._mismatches = 0
            return IdentityStatus.UNKNOWN
        dimension_change = shape != self._shape
        if dimension_change:
            mismatch = True
        else:
            if grid.shape != self._reference.shape:
                self.interrupt()
                return IdentityStatus.UNKNOWN
            residual = normalized_difference(self._reference, grid)
            rows, cols = shape
            h, w = grid.shape
            per_cell = residual.reshape(rows, h // rows, cols, w // cols).mean(axis=(1, 3))
            correlation, texture = cell_structure(self._reference, grid, shape)
            textured = texture >= cfg.min_structure_std
            changes = (textured & (correlation < cfg.structure_correlation)) | (
                ~textured & (per_cell >= cfg.cell_difference)
            )
            mismatch = float(changes[visible.astype(bool)].mean()) >= cfg.changed_fraction
        if not mismatch and not content_mismatch:
            self._mismatches = 0
            return IdentityStatus.SAME
        if dimension_change or content_mismatch:
            self._mismatches += 1
        else:
            self._mismatches = 0
        if self._mismatches >= cfg.confirmation_frames:
            return IdentityStatus.CHANGED
        return IdentityStatus.SUSPECT
