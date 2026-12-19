"""Orientation hypotheses for T1 and T5. No word search here."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .reader import Cell, Reader


@dataclass(frozen=True)
class Orientation:
    turns_ccw: int
    readings: np.ndarray
    word_count: int
    mean_confidence: float
    transform: np.ndarray


def rank_orientations(
    reader: Reader,
    grid: np.ndarray,
    cells: list[Cell],
    count_exact: Callable[[np.ndarray], int],
    occluded: np.ndarray | None = None,
) -> list[Orientation]:
    """Rank by distinct exact words then confidence. R maps input G pixel centers to output."""
    h, w = grid.shape[:2]
    transform = np.eye(3)
    results = []
    for k in range(4):
        rotated = []
        for c in cells:
            x, y, right, bottom = c.bounds_g
            for turn in range(k):
                width = grid.shape[1 - turn % 2]
                x, y, right, bottom = y, width - right, bottom, width - x
            rotated.append(_Region(c.row, c.col, (x, y, right, bottom)))
        mask = None if occluded is None else np.rot90(occluded, k)
        original_order = reader.read(np.rot90(grid, k), rotated, mask)
        readings = np.rot90(original_order, k).copy()
        quality = sum(r.confidence for r in readings.flat) / readings.size
        results.append(Orientation(k, readings, count_exact(readings), quality, transform))
        transform = np.array([[0, 1, 0], [-1, 0, w - 1], [0, 0, 1]]) @ transform
        h, w = w, h
    return sorted(results, key=lambda r: (r.word_count, r.mean_confidence), reverse=True)


@dataclass
class _Region:
    row: int
    col: int
    bounds_g: tuple[int, int, int, int]
