"""Validate word-search candidates using classical computer vision."""

import cv2 as cv
import numpy as np

from .t2_grid_dimensions import GridDimensions

# ============================================================
# Validation parameters
# ============================================================

MIN_REGULARITY_SCORE = 0.65

MIN_COMPONENT_SPAN = 0.28
MAX_COMPONENT_SPAN = 0.95

MIN_INK_DENSITY = 0.015
MAX_INK_DENSITY = 0.48

MAX_CENTER_DEVIATION = 0.32

MIN_VALID_CELL_RATIO = 0.75
MIN_VALID_AXIS_RATIO = 0.50


# ============================================================
# Grid validation
# ============================================================


def validate_grid(
    dimensions: GridDimensions,
) -> tuple[bool, str]:
    """Validate a grid candidate and explain its decision."""

    # --------------------------------------------------------
    # Test 01: Regularity score
    # --------------------------------------------------------

    if not np.isfinite(dimensions.score) or dimensions.score < MIN_REGULARITY_SCORE:
        return (
            False,
            "Low regularity score",
        )

    # --------------------------------------------------------
    # Test 02: Cell spacing
    # --------------------------------------------------------

    x = dimensions.col_centers
    y = dimensions.row_centers

    if len(x) < 2 or len(y) < 2:
        return (
            False,
            "Insufficient grid centers",
        )

    if (
        not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.any(np.diff(x) <= 0)
        or np.any(np.diff(y) <= 0)
    ):
        return (
            False,
            "Invalid grid centers",
        )

    px = float(np.median(np.diff(x)))

    py = float(np.median(np.diff(y)))

    if not (px > 0 and py > 0):
        return (
            False,
            "Invalid cell spacing",
        )

    # --------------------------------------------------------
    # Test 03: Connected components
    # --------------------------------------------------------

    mask = dimensions.mask

    _, _, stats, centers = cv.connectedComponentsWithStats(
        mask,
        connectivity=8,
    )

    # Ignore the background component.
    if len(stats) <= 1:
        return (
            False,
            "No foreground components",
        )

    w, h, area = stats[1:, 2:].T

    # --------------------------------------------------------
    # Test 04: Component size
    # --------------------------------------------------------

    span = np.maximum(
        w / px,
        h / py,
    )

    # --------------------------------------------------------
    # Test 05: Component ink density
    # --------------------------------------------------------

    density = area / (px * py)

    keep = (
        (span >= MIN_COMPONENT_SPAN)
        & (span <= MAX_COMPONENT_SPAN)
        & (density >= MIN_INK_DENSITY)
        & (density <= MAX_INK_DENSITY)
    )

    if not np.any(keep):
        return (
            False,
            "No plausible letter components",
        )

    # Extract the centers of plausible components.
    cx, cy = centers[1:][keep].T

    # --------------------------------------------------------
    # Test 06: Assign components to cells
    # --------------------------------------------------------

    col_boundaries = (x[:-1] + x[1:]) / 2

    row_boundaries = (y[:-1] + y[1:]) / 2

    c = np.searchsorted(
        col_boundaries,
        cx,
    )

    r = np.searchsorted(
        row_boundaries,
        cy,
    )

    # --------------------------------------------------------
    # Test 07: Component alignment
    # --------------------------------------------------------

    horizontal_error = np.abs(cx - x[c])

    vertical_error = np.abs(cy - y[r])

    near = (horizontal_error <= MAX_CENTER_DEVIATION * px) & (
        vertical_error <= MAX_CENTER_DEVIATION * py
    )

    # --------------------------------------------------------
    # Test 08: Count components inside each cell
    # --------------------------------------------------------

    counts = np.zeros(
        (
            dimensions.rows,
            dimensions.cols,
        ),
        dtype=np.int32,
    )

    np.add.at(
        counts,
        (
            r[near],
            c[near],
        ),
        1,
    )

    # A plausible cell contains one centered component.
    good = counts == 1

    # --------------------------------------------------------
    # Test 09: Overall cell validity
    # --------------------------------------------------------

    valid_ratio = float(good.mean())

    if valid_ratio < MIN_VALID_CELL_RATIO:
        return (
            False,
            f"Valid cells: {valid_ratio:.1%}",
        )

    # --------------------------------------------------------
    # Test 10: Row and column consistency
    # --------------------------------------------------------

    row_validity = good.mean(
        axis=1,
    )

    col_validity = good.mean(
        axis=0,
    )

    if row_validity.min() < MIN_VALID_AXIS_RATIO:
        return (
            False,
            "Sparse or invalid row",
        )

    if col_validity.min() < MIN_VALID_AXIS_RATIO:
        return (
            False,
            "Sparse or invalid column",
        )

    # --------------------------------------------------------
    # Candidate accepted
    # --------------------------------------------------------

    return (
        True,
        f"Accepted: {valid_ratio:.1%} valid cells",
    )
