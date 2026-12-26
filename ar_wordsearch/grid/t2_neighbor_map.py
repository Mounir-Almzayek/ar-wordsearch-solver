"""Build and visualize eight-directional cell neighborhoods."""

import cv2 as cv
import numpy as np

from .t2_cell_map import Cell


def build_neighbor_map(
    cells: list[list[Cell]],
) -> None:
    """Assign valid neighboring coordinates to every cell."""

    if not cells:
        return

    rows = len(cells)
    cols = len(cells[0])

    # Validate the rectangular structure.
    if not cols or any(len(row) != cols for row in cells):
        raise ValueError("Expected a rectangular cell map")

    # Examine every cell.
    for r, row in enumerate(cells):
        for c, cell in enumerate(row):
            # Examine all eight surrounding positions.
            cell.neighbors = tuple(
                (r + dr, c + dc)
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if ((dr or dc) and 0 <= r + dr < rows and 0 <= c + dc < cols)
            )


def highlight_neighbors(
    preview: np.ndarray,
    cells: list[list[Cell]],
    r: int,
    c: int,
) -> None:
    """Highlight the selected cell and its neighbors in place."""

    height, width = preview.shape[:2]

    rows = len(cells)
    cols = len(cells[0])

    if not (0 <= r < rows and 0 <= c < cols):
        raise ValueError("Selected cell is outside the grid")

    # Calculate displayed cell dimensions.
    dx = width // cols
    dy = height // rows

    def outline(
        i: int,
        j: int,
        color: tuple[int, int, int],
    ) -> None:
        """Draw a boundary around a displayed cell."""

        x = j * dx
        y = i * dy

        cv.rectangle(
            preview,
            (x + 2, y + 2),
            (x + dx - 3, y + dy - 3),
            color,
            2,
        )

    selected = cells[r][c]

    # Green boundaries for neighboring cells.
    for nr, nc in selected.neighbors:
        outline(
            nr,
            nc,
            (0, 200, 0),
        )

    # Red boundary for the selected cell.
    outline(
        r,
        c,
        (0, 0, 255),
    )


def print_neighbor_information(
    cells: list[list[Cell]],
    r: int,
    c: int,
) -> None:
    """Print the selected cell and neighborhood statistics."""

    if not cells:
        print("No cell map available")
        return

    selected = cells[r][c]

    print("\n--- Stage 11: Neighbor Map ---")

    print(
        "Selected cell:",
        (selected.row, selected.col),
    )

    print(
        "Number of neighbors:",
        len(selected.neighbors),
    )

    print("Neighbors:")

    for nr, nc in selected.neighbors:
        neighbor = cells[nr][nc]

        print(
            f"Cell ({nr}, {nc})"
            f" | Canonical center: {neighbor.center_g}"
            f" | Camera center: {neighbor.center_f}"
        )

    # Count directed neighbor relationships.
    total_connections = sum(len(cell.neighbors) for row in cells for cell in row)

    print(
        "Total directed connections:",
        total_connections,
    )
