import cv2 as cv
import numpy as np


def order_corners(candidate: np.ndarray) -> np.ndarray:
    """Order four corners clockwise from a geometric top-left anchor."""
    points = np.asarray(candidate, dtype=np.float32).reshape(4, 2)
    offsets = points - points.mean(axis=0)
    angles = np.arctan2(offsets[:, 1], offsets[:, 0])
    ordered = points[np.argsort(angles)]
    start = np.lexsort((ordered[:, 0], ordered[:, 1], ordered.sum(axis=1)))[0]
    return np.roll(ordered, -int(start), axis=0)


def remove_duplicates(
    candidates: list[np.ndarray], distance_ratio: float = 0.04
) -> list[np.ndarray]:
    """Suppress near-identical quadrilaterals, retaining the outer boundary."""
    unique = []
    for candidate in sorted(candidates, key=cv.contourArea, reverse=True):
        corners = order_corners(candidate)
        threshold = distance_ratio * np.sqrt(cv.contourArea(candidate))
        duplicate = False
        for existing in unique:
            existing_corners = order_corners(existing)
            for shift in range(4):
                aligned = np.roll(existing_corners, shift, axis=0)
                if np.max(np.linalg.norm(corners - aligned, axis=1)) < threshold:
                    duplicate = True
                    break
            if duplicate:
                break
        if not duplicate:
            unique.append(candidate)
    return unique
