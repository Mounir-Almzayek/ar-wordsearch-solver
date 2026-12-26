"""T2 grid detection and perspective geometry."""

from dataclasses import dataclass

import cv2
import numpy as np

from .t2_canonical_grid import CanonicalGrid, build_canonical_grid
from .t2_cell_map import Cell, build_cell_map
from .t2_contours import extract_contours
from .t2_corner_ordering import order_corners, remove_duplicates
from .t2_corner_refinement import refine_corners
from .t2_grid_dimensions import estimate_grid_dimensions
from .t2_grid_rejection import validate_grid
from .t2_homography import compute_homography, transform_points
from .t2_neighbor_map import build_neighbor_map
from .t2_perspective_warping import warp_perspective
from .t2_quadrilaterals import find_quadrilaterals


@dataclass
class Detection:
    """Store the complete result of a successful grid detection."""

    corners_f: np.ndarray
    grid: CanonicalGrid
    cells: list[list[Cell]]
    score: float


def detect(
    gray: np.ndarray,
    binary: np.ndarray,
    warp_size: int = 320,
    max_dimension: int = 16,
    cell_size: int = 32,
    debug: list[str] | None = None,
) -> Detection | None:
    """Detect a word-search grid from aligned uint8 images.

    The binary image must contain white foreground ink.
    Return None when no candidate satisfies the validation criteria.
    """

    if gray.ndim != 2 or not gray.size or gray.shape != binary.shape:
        raise ValueError("Expected matching, nonempty grayscale and binary images")

    if gray.dtype != np.uint8 or binary.dtype != np.uint8:
        raise ValueError("Expected uint8 images")

    if not (64 <= warp_size <= 1024 and 8 <= max_dimension <= 24 and 8 <= cell_size <= 128):
        raise ValueError("Invalid warp, dimension or cell size")

    # Extract and deduplicate convex quadrilaterals.
    contours, _ = extract_contours(binary)
    quads = remove_duplicates(find_quadrilaterals(contours, gray.size))

    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)

    ranked = []
    log = debug if debug is not None else []
    log.append(f"Unique quadrilaterals: {len(quads)}")

    for i, quad in enumerate(quads, 1):
        corners = refine_corners(gray, order_corners(quad))

        try:
            # Compute and verify the normalized homography.
            compute_homography(corners, unit)  # Reject degenerate geometry before OpenCV.
            forward = cv2.getPerspectiveTransform(
                corners.astype(np.float32), unit.astype(np.float32)
            )
            inverse = np.linalg.inv(forward)

            f_err = np.linalg.norm(transform_points(corners, forward) - unit, axis=1)
            i_err = np.linalg.norm(transform_points(unit, inverse) - corners, axis=1)

            if f_err.max() > 1e-5 or i_err.max() > 0.01:
                log.append(f"C{i}: inaccurate corner mapping")
                continue

            preview = warp_perspective(gray, inverse, width=warp_size, height=warp_size)

        except (ValueError, np.linalg.LinAlgError) as error:
            log.append(f"C{i}: {error}")
            continue

        # Estimate grid dimensions.
        dims = estimate_grid_dimensions(preview, max_dimension)

        if dims is None:
            log.append(f"C{i}: unknown dimensions")
            continue

        # Validate the candidate before selection.
        valid, reason = validate_grid(dims)

        log.append(f"C{i}: {dims.rows}x{dims.cols} score={dims.score:.3f} {reason}")

        if valid:
            ranked.append((dims.score, i, corners, inverse, dims))

    # Try valid candidates in descending regularity order.
    for score, i, corners, inverse, dims in sorted(ranked, key=lambda x: x[0], reverse=True):
        grid = build_canonical_grid(gray, inverse, dims, cell_px=cell_size)

        if grid is None:
            log.append(f"C{i}: canonical warp failed")
            continue

        # Extract cells and assign eight-directional neighbors.
        cells = build_cell_map(grid)
        build_neighbor_map(cells)

        log.append(f"Selected C{i}")

        return Detection(
            corners_f=corners,
            grid=grid,
            cells=cells,
            score=float(score),
        )

    return None
