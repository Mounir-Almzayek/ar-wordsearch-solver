"""Extract and project individual cells from a canonical grid."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .t2_canonical_grid import CanonicalGrid
from .t2_homography import transform_points


@dataclass
class Cell:
    """Store the geometry, image and neighbors of one cell."""

    row: int
    col: int

    bounds_g: tuple[int, int, int, int]

    center_g: tuple[float, float]
    center_f: tuple[float, float]

    image: np.ndarray

    neighbors: tuple[tuple[int, int], ...] = ()


def build_cell_map(
    grid: CanonicalGrid,
) -> list[list[Cell]]:
    """Extract individual cells and project their centers."""

    rows = grid.rows
    cols = grid.cols
    p = grid.cell_px

    # Validate canonical geometry.
    if rows <= 0 or cols <= 0 or p <= 0:
        raise ValueError("Invalid grid dimensions")

    expected_shape = (
        rows * p,
        cols * p,
    )

    if grid.image.shape != expected_shape or grid.image.dtype != np.uint8:
        raise ValueError("Invalid canonical grayscale image")

    # Generate all row and column indices.
    rr, cc = np.indices(
        (rows, cols),
        dtype=np.float64,
    )

    # Calculate cell centers in canonical coordinates.
    centers_g = np.stack(
        (
            (cc + 0.5) * p,
            (rr + 0.5) * p,
        ),
        axis=-1,
    )

    # Project all centers into the original camera frame.
    centers_f = transform_points(
        centers_g.reshape(-1, 2),
        grid.H_g2f,
    ).reshape(rows, cols, 2)

    cells = []

    for r in range(rows):
        cell_row = []

        for c in range(cols):
            # Calculate cell boundaries.
            x0 = c * p
            y0 = r * p

            x1 = x0 + p
            y1 = y0 + p

            # Extract the individual cell image.
            cell_image = grid.image[
                y0:y1,
                x0:x1,
            ].copy()

            # Store cell information.
            cell = Cell(
                row=r,
                col=c,
                bounds_g=(
                    x0,
                    y0,
                    x1,
                    y1,
                ),
                center_g=tuple(map(float, centers_g[r, c])),
                center_f=tuple(map(float, centers_f[r, c])),
                image=cell_image,
            )

            cell_row.append(cell)

        cells.append(cell_row)

    return cells


def draw_cell_map(
    grid: CanonicalGrid,
    cells: list[list[Cell]],
) -> np.ndarray:
    """Display cell indices and centers."""

    # Enlarge only the visualization.
    # The actual cell images remain unchanged.
    display_px = max(
        48,
        grid.cell_px,
    )

    width = grid.cols * display_px
    height = grid.rows * display_px

    preview = cv.resize(
        grid.image,
        (width, height),
        interpolation=cv.INTER_NEAREST,
    )

    preview = cv.cvtColor(
        preview,
        cv.COLOR_GRAY2BGR,
    )

    # Horizontal cell boundaries.
    for r in range(1, grid.rows):
        y = r * display_px

        cv.line(
            preview,
            (0, y),
            (width - 1, y),
            (0, 165, 255),
            1,
        )

    # Vertical cell boundaries.
    for c in range(1, grid.cols):
        x = c * display_px

        cv.line(
            preview,
            (x, 0),
            (x, height - 1),
            (0, 165, 255),
            1,
        )

    # Draw cell indices and centers.
    for cell_row in cells:
        for cell in cell_row:
            x0 = cell.col * display_px
            y0 = cell.row * display_px

            cx = x0 + display_px // 2
            cy = y0 + display_px // 2

            # Draw the cell center.
            cv.circle(
                preview,
                (cx, cy),
                2,
                (0, 255, 0),
                -1,
            )

            # Draw row and column indices.
            cv.putText(
                preview,
                f"{cell.row},{cell.col}",
                (x0 + 2, y0 + 10),
                cv.FONT_HERSHEY_SIMPLEX,
                0.3,
                (255, 0, 0),
                1,
                cv.LINE_AA,
            )

    return preview


def draw_projected_centers(
    frame: np.ndarray,
    cells: list[list[Cell]],
) -> np.ndarray:
    """Draw cell centers on the original camera frame."""

    output = frame.copy()

    height, width = output.shape[:2]

    for cell_row in cells:
        for cell in cell_row:
            x, y = np.rint(cell.center_f).astype(int)

            # Ensure the projected point is inside the frame.
            if 0 <= x < width and 0 <= y < height:
                cv.circle(
                    output,
                    (int(x), int(y)),
                    2,
                    (255, 0, 255),
                    -1,
                )

    return output
