"""Finds a letter grid by the regular placement of its letters, without any printed frame."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

JOIN_PX = 9  # vertical distance between a letter and its dots on the detection image
_MAX_MARKS = 900
_STEP_ERROR = 0.28  # allowed distance from the predicted place, in cells
_MIN_FILLED = 0.85  # share of the cells that must hold exactly one centered mark
_MIN_LINE_FILLED = 0.6  # share of a single row or column


@dataclass(frozen=True)
class Lattice:
    """Letter centers as a grid. matrix maps (col, row) indices to image pixels."""

    matrix: np.ndarray
    shape: tuple[int, int]

    def cells_to_image(self, cell_px: int) -> np.ndarray:
        """Homography from continuous cell-boundary coordinates of G to the image."""
        scale = 1 / cell_px
        return self.matrix @ np.array([[scale, 0, -0.5], [0, scale, -0.5], [0, 0, 1]])


def letter_marks(ink: np.ndarray) -> np.ndarray:
    """Box centers [N,2] of the connected parts of an ink mask that can be letters."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    x, y, w, h, area = stats[1:count].T
    longest = np.maximum(w, h)
    limit = 0.12 * min(ink.shape)
    keep = (longest >= 7) & (longest <= limit) & (area >= 10) & (area <= 0.9 * w * h + 12)
    centers = np.column_stack((x + (w - 1) / 2, y + (h - 1) / 2))[keep].astype(np.float64)
    if len(centers) > _MAX_MARKS:  # keep the largest ones
        centers = centers[np.argsort(-longest[keep])[:_MAX_MARKS]]
    return centers


def _nearest(points: np.ndarray, place: np.ndarray) -> tuple[int, float]:
    distance = np.hypot(points[:, 0] - place[0], points[:, 1] - place[1])
    index = int(distance.argmin())
    return index, float(distance[index])


def _steps(points: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Two steps to neighbors that repeat on both sides of the seed, shortest first."""
    offsets = points - points[seed]
    order = np.argsort(np.hypot(*offsets.T))[1:9]
    best = None
    for i in order:
        for j in order:
            u, v = offsets[i], offsets[j]
            lengths = np.hypot(*u), np.hypot(*v)
            # u points to the right and v down, so that no solution is a mirror image.
            if not (abs(u[0]) >= abs(u[1]) and u[0] > 0 and u[0] * v[1] - u[1] * v[0] > 0):
                continue
            sine = (u[0] * v[1] - u[1] * v[0]) / (lengths[0] * lengths[1])
            if sine < 0.6 or not 0.45 < lengths[0] / lengths[1] < 2.2:
                continue
            total = sum(lengths)
            if best is not None and total >= best[0]:
                continue
            limit = _STEP_ERROR * min(lengths)
            places = points[seed] + np.array([-u, -v, u + v, -u - v])
            if all(_nearest(points, place)[1] <= limit for place in places):
                best = total, u, v
    return None if best is None else (best[1], best[2])


def _grow(points: np.ndarray, seed: int, u: np.ndarray, v: np.ndarray) -> dict:
    """Walk from letter to letter. Steps adapt on the way, because of perspective and bends."""
    found = {(0, 0): seed}
    steps = {(0, 0): (u, v)}
    used = {seed}
    queue = deque([(0, 0)])
    while queue:
        cell = queue.popleft()
        u, v = steps[cell]
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            target = cell[0] + dx, cell[1] + dy
            if target in found or max(abs(target[0]), abs(target[1])) > 20:
                continue
            step = dx * u + dy * v
            index, error = _nearest(points, points[found[cell]] + step)
            if error > _STEP_ERROR * np.hypot(*step) or index in used:
                continue
            seen = points[index] - points[found[cell]]
            sign = dx + dy
            steps[target] = (
                (0.6 * u + 0.4 * sign * seen, v) if dx else (u, 0.6 * v + 0.4 * sign * seen)
            )
            found[target] = index
            used.add(index)
            queue.append(target)
    return found


def _trim(filled: np.ndarray) -> tuple[int, int, int, int]:
    """Drop outer rows and columns that are mostly empty. Returns top, bottom, left, right."""
    top, left = 0, 0
    bottom, right = filled.shape
    while bottom - top > 1 and right - left > 1:
        part = filled[top:bottom, left:right]
        lines = part[0].mean(), part[-1].mean(), part[:, 0].mean(), part[:, -1].mean()
        worst = int(np.argmin(lines))
        if lines[worst] >= _MIN_LINE_FILLED:
            break
        top, bottom = top + (worst == 0), bottom - (worst == 1)
        left, right = left + (worst == 2), right - (worst == 3)
    return top, bottom, left, right


def _fit(points: np.ndarray, found: dict) -> Lattice | None:
    cells = np.array(list(found), np.float64)
    places = points[list(found.values())]
    pitch = float(np.median(np.hypot(*np.diff(places[np.lexsort(cells.T)], axis=0).T)))
    matrix, _ = cv2.findHomography(cells, places, cv2.RANSAC, 0.2 * pitch)
    if matrix is None or abs(np.linalg.det(matrix)) < 1e-9:
        return None
    # Count all marks again, also those that the walk did not reach.
    grid = cv2.perspectiveTransform(points[:, None], np.linalg.inv(matrix))[:, 0]
    index = np.rint(grid)
    near = np.abs(grid - index).max(axis=1) <= _STEP_ERROR
    low = cells.min(axis=0) - 1
    size = (cells.max(axis=0) - low + 2).astype(int)
    col, row = (index[near] - low).astype(int).T
    inside = (col >= 0) & (col < size[0]) & (row >= 0) & (row < size[1])
    counts = np.zeros((size[1], size[0]), int)
    np.add.at(counts, (row[inside], col[inside]), 1)
    top, bottom, left, right = _trim(counts >= 1)
    shape = bottom - top, right - left
    if not all(8 <= n <= 16 for n in shape):
        return None
    if (counts[top:bottom, left:right] >= 1).mean() < _MIN_FILLED:
        return None
    start = np.array([[1, 0, left + low[0]], [0, 1, top + low[1]], [0, 0, 1]])
    return Lattice(matrix @ start, shape)


def find_lattice(ink: np.ndarray) -> Lattice | None:
    """Largest regular grid of 8 to 16 rows and columns in a uint8 ink mask, or None.

    Arabic letters can consist of a body and dots. If no grid is found, nearby parts are joined
    and the search runs once more.
    """
    found = _search(letter_marks(ink))
    if found is None:
        joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((JOIN_PX, 5), np.uint8))
        found = _search(letter_marks(joined))
    return found


def _search(points: np.ndarray, seeds: int = 40) -> Lattice | None:
    if len(points) < 64:
        return None
    middle = np.median(points, axis=0)
    order = np.argsort(np.hypot(*(points - middle).T))
    best: dict = {}
    for seed in order[:: max(1, len(order) // seeds)]:
        if seed in best.values():  # already part of the best grid
            continue
        steps = _steps(points, int(seed))
        if steps is None:
            continue
        found = _grow(points, int(seed), *steps)
        if len(found) > len(best):
            best = found
        if len(best) > 0.6 * len(points):
            break
    return _fit(points, best) if len(best) >= 0.7 * 64 else None
