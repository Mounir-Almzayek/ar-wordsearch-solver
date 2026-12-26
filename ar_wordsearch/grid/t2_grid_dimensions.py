"""Estimate grid dimensions from rectified grayscale images."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass
class GridDimensions:
    """Store provisional dimensions, pixel centers and ink profiles."""

    rows: int
    cols: int
    row_centers: np.ndarray
    col_centers: np.ndarray
    row_profile: np.ndarray
    col_profile: np.ndarray
    mask: np.ndarray
    score: float


def letter_mask(gray: np.ndarray) -> np.ndarray:
    """Keep plausible letter-sized components in a uint8 0/1 mask."""

    height, width = gray.shape

    _, binary = cv.threshold(
        gray,
        0,
        255,
        cv.THRESH_BINARY_INV | cv.THRESH_OTSU,
    )

    _, labels, stats, _ = cv.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )

    x, y, bw, bh, area = stats.T

    keep = (
        (bw >= 2)
        & (bh >= 2)
        & (bw <= 0.14 * width)
        & (bh <= 0.14 * height)
        & (area >= max(4, 0.00002 * height * width))
        & (x > 0)
        & (y > 0)
        & (x + bw < width)
        & (y + bh < height)
    )

    keep[0] = False

    return keep[labels].astype(np.uint8)


def estimate_axis(
    profile: np.ndarray,
    max_dimension: int = 16,
) -> tuple[np.ndarray, float] | None:
    """Find regularly spaced ink bands with flexible border margins."""

    length = len(profile)

    if length < 64:
        return None

    kernel_size = max(
        3,
        int(round(length / 100)) | 1,
    )

    kernel = np.ones(kernel_size) / kernel_size

    smooth = np.convolve(
        profile,
        kernel,
        mode="same",
    )

    peak = float(smooth.max())

    if peak <= 0:
        return None

    hypotheses = {}

    thresholds = (0.10, 0.18, 0.26, 0.34)

    for fraction in thresholds:
        active = smooth >= fraction * peak

        changes = np.diff(
            np.pad(
                active.astype(np.int8),
                (1, 1),
            )
        )

        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)

        centers = np.array(
            [
                np.average(
                    np.arange(a, b),
                    weights=smooth[a:b],
                )
                for a, b in zip(starts, ends)
                if b - a >= 2
            ],
            dtype=np.float64,
        )

        count = len(centers)

        if not 8 <= count <= max_dimension:
            continue

        gaps = np.diff(centers)

        pitch = float(np.median(gaps))

        if pitch <= 0:
            continue

        # Evaluate regularity of consecutive letter bands.
        spacing_error = float(np.sqrt(np.mean(((gaps - pitch) / pitch) ** 2)))

        if spacing_error > 0.20:
            continue

        if np.max(np.abs(gaps - pitch)) > 0.40 * pitch:
            continue

        # Measure the actual margins independently.
        # Printed grids may have additional padding.
        left_margin = (centers[0] + 0.5) / pitch

        right_margin = (length - centers[-1] - 0.5) / pitch

        if not (0.10 <= left_margin <= 1.65 and 0.10 <= right_margin <= 1.65):
            continue

        # Reject highly asymmetric layouts.
        if abs(left_margin - right_margin) > 0.75:
            continue

        padding_error = (abs(left_margin - 0.5) + abs(right_margin - 0.5)) / 2

        score = 1.0 - spacing_error - 0.15 * padding_error

        hypotheses.setdefault(count, []).append((centers, score))

    ranked = []

    for items in hypotheses.values():
        centers, score = max(
            items,
            key=lambda item: item[1],
        )

        support = len(items) / len(thresholds)

        score *= 0.8 + 0.2 * support

        ranked.append((centers, float(score)))

    ranked.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    if not ranked:
        return None

    # Reject ambiguous dimension estimates.
    if len(ranked) > 1:
        if ranked[0][1] - ranked[1][1] < 0.05:
            return None

    return ranked[0]


def cell_occupancy(
    mask: np.ndarray,
    row_centers: np.ndarray,
    col_centers: np.ndarray,
) -> np.ndarray:
    """Check that the estimated lattice contains letter ink."""

    row_pitch = float(np.median(np.diff(row_centers)))

    col_pitch = float(np.median(np.diff(col_centers)))

    height, width = mask.shape

    occupied = np.zeros(
        (
            len(row_centers),
            len(col_centers),
        ),
        dtype=bool,
    )

    for r, y in enumerate(row_centers):
        top = max(
            0,
            int(np.ceil(y - 0.45 * row_pitch)),
        )

        bottom = min(
            height,
            int(np.floor(y + 0.45 * row_pitch)) + 1,
        )

        for c, x in enumerate(col_centers):
            left = max(
                0,
                int(np.ceil(x - 0.45 * col_pitch)),
            )

            right = min(
                width,
                int(np.floor(x + 0.45 * col_pitch)) + 1,
            )

            cell = mask[top:bottom, left:right]

            occupied[r, c] = np.count_nonzero(cell) >= 2

    return occupied


def estimate_grid_dimensions(
    gray: np.ndarray,
    max_dimension: int = 16,
) -> GridDimensions | None:
    """Estimate rows and columns independently."""

    if gray.ndim != 2 or gray.dtype != np.uint8 or min(gray.shape) < 64:
        raise ValueError("Expected uint8 grayscale image of at least 64x64")

    if not 8 <= max_dimension <= 24:
        raise ValueError("max_dimension must be between 8 and 24")

    mask = letter_mask(gray)

    row_profile = np.sum(mask, axis=1)
    col_profile = np.sum(mask, axis=0)

    row_result = estimate_axis(
        row_profile,
        max_dimension,
    )

    col_result = estimate_axis(
        col_profile,
        max_dimension,
    )

    if row_result is None or col_result is None:
        return None

    row_centers, row_score = row_result
    col_centers, col_score = col_result

    # Verify that the independent row and column estimates
    # actually form a two-dimensional grid.
    occupied = cell_occupancy(
        mask,
        row_centers,
        col_centers,
    )

    occupancy = float(occupied.mean())

    if occupancy < 0.80:
        return None

    # Reject candidates with almost empty rows or columns.
    if occupied.mean(axis=0).min() < 0.60 or occupied.mean(axis=1).min() < 0.60:
        return None

    score = (
        min(
            row_score,
            col_score,
        )
        * occupancy
    )

    return GridDimensions(
        rows=len(row_centers),
        cols=len(col_centers),
        row_centers=row_centers,
        col_centers=col_centers,
        row_profile=row_profile,
        col_profile=col_profile,
        mask=mask,
        score=score,
    )
