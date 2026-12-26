"""Build a canonical grid image with square cells."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .t2_grid_dimensions import GridDimensions
from .t2_homography import transform_points
from .t2_perspective_warping import warp_perspective


@dataclass
class CanonicalGrid:
    """Store the canonical image and its geometry."""

    image: np.ndarray
    rows: int
    cols: int
    cell_px: int
    H_f2g: np.ndarray
    H_g2f: np.ndarray


def axis_bounds(
    centers: np.ndarray,
    length: int,
) -> tuple[float, float] | None:
    """Estimate the outer boundaries of regularly spaced cells."""

    indices = np.arange(
        len(centers),
        dtype=np.float64,
    )

    # Fit a regular lattice to the estimated letter centers.
    pitch, offset = np.polyfit(
        indices,
        centers + 0.5,
        1,
    )

    if not np.isfinite(pitch) or pitch <= 0:
        return None

    predicted = offset + pitch * indices

    # Reject excessive deviation from the regular lattice.
    if np.max(np.abs(centers + 0.5 - predicted)) > 0.25 * pitch:
        return None

    # Extrapolate by half a cell at each end.
    start = offset - pitch / 2

    end = offset + (len(centers) - 0.5) * pitch

    # Allow small extrapolation errors.
    if start < -0.25 * pitch or end > length + 0.25 * pitch:
        return None

    # Convert to normalized coordinates.
    return (
        float(start / length),
        float(end / length),
    )


def build_canonical_grid(
    gray: np.ndarray,
    H_inv: np.ndarray,
    dimensions: GridDimensions,
    cell_px: int = 32,
) -> CanonicalGrid | None:
    """Create a canonical image containing square cells."""

    if cell_px <= 0:
        raise ValueError("Cell size must be positive")

    row_bounds = axis_bounds(
        dimensions.row_centers,
        len(dimensions.row_profile),
    )

    col_bounds = axis_bounds(
        dimensions.col_centers,
        len(dimensions.col_profile),
    )

    if row_bounds is None or col_bounds is None:
        return None

    top, bottom = row_bounds
    left, right = col_bounds

    # Calculate final canonical dimensions.
    width = dimensions.cols * cell_px
    height = dimensions.rows * cell_px

    # Remove additional padding around the letter lattice.
    crop_transform = np.array(
        [
            [right - left, 0, left],
            [0, bottom - top, top],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )

    # Canonical normalized coordinates to camera coordinates.
    H_normalized_g2f = H_inv @ crop_transform

    # Convert canonical pixel coordinates to normalized coordinates.
    scale = np.diag(
        [
            1 / width,
            1 / height,
            1.0,
        ]
    )

    # Canonical grid to original camera frame.
    H_g2f = H_normalized_g2f @ scale

    try:
        # Original camera frame to canonical grid.
        H_f2g = np.linalg.inv(H_g2f)

        sample_corners = np.array(
            [
                [0.5, 0.5],
                [width - 0.5, 0.5],
                [width - 0.5, height - 0.5],
                [0.5, height - 0.5],
            ],
            dtype=np.float64,
        )

        source = transform_points(
            sample_corners,
            H_g2f,
        )

        # Reject sampling outside the original camera image.
        if np.any(source < 0) or np.any(
            source
            > [
                gray.shape[1] - 1,
                gray.shape[0] - 1,
            ]
        ):
            return None

        # Warp directly from the original grayscale image.
        # Avoid performing interpolation twice.
        image = warp_perspective(
            gray,
            H_normalized_g2f,
            width=width,
            height=height,
        )

    except (ValueError, np.linalg.LinAlgError):
        return None

    return CanonicalGrid(
        image=image,
        rows=dimensions.rows,
        cols=dimensions.cols,
        cell_px=cell_px,
        H_f2g=H_f2g,
        H_g2f=H_g2f,
    )


def draw_canonical_grid(
    grid: CanonicalGrid,
) -> np.ndarray:
    """Draw square cell boundaries for visualization."""

    preview = cv.cvtColor(
        grid.image,
        cv.COLOR_GRAY2BGR,
    )

    height, width = grid.image.shape

    # Horizontal cell boundaries.
    for r in range(1, grid.rows):
        y = r * grid.cell_px

        cv.line(
            preview,
            (0, y),
            (width - 1, y),
            (0, 165, 255),
            1,
        )

    # Vertical cell boundaries.
    for c in range(1, grid.cols):
        x = c * grid.cell_px

        cv.line(
            preview,
            (x, 0),
            (x, height - 1),
            (0, 165, 255),
            1,
        )

    return preview
