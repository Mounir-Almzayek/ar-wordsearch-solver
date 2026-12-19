"""Split dark isolated Arabic glyphs into body and detached dot groups."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Parts:
    """Disjoint uint8 masks (255 = foreground) in the original cell coordinates."""

    body: np.ndarray
    dots: np.ndarray
    groups: int  # Connected groups, not a linguistic count of dots.


@dataclass(frozen=True)
class Settings:
    min_contrast: int = 20
    min_body_fraction: float = 0.005
    min_relative_area: float = 0.01
    max_relative_area: float = 0.45
    inner_solidity: float = 0.78


def segment(image: np.ndarray, config: Settings = Settings()) -> Parts | None:
    """Read a gray or BGR uint8 cell without using its letter or font label."""
    if image.dtype != np.uint8 or not image.size:
        raise ValueError("Expected nonempty uint8 image")
    if image.ndim == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim != 2:
        raise ValueError("Expected gray or BGR image")
    if np.ptp(image) < config.min_contrast:
        return None
    _, ink = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    h, w = image.shape
    ids = []
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        if x > 0 and y > 0 and x + bw < w and y + bh < h:
            ids.append(i)
    if not ids:
        return None
    primary = max(ids, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    left, top, width, height, area = stats[primary]
    if area < config.min_body_fraction * image.size:
        return None
    body = cv2.compare(labels, int(primary), cv2.CMP_EQ)
    dots = np.zeros_like(ink)
    groups = 0
    for i in ids:
        if i == primary:
            continue
        x, y, bw, bh, size = stats[i]
        if size < max(3, area * config.min_relative_area):
            continue
        if size > area * config.max_relative_area:
            return None
        component = labels == i
        # A concave mark fully inside the body box may be part of kaf.
        inside = left <= x and top <= y and x + bw <= left + width and y + bh <= top + height
        if inside:
            contours, _ = cv2.findContours(
                component.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            contour = max(contours, key=cv2.contourArea)
            hull_area = cv2.contourArea(cv2.convexHull(contour))
            if hull_area and cv2.contourArea(contour) / hull_area < config.inner_solidity:
                body[component] = 255
                continue
        dots[component] = 255
        groups += 1
    return Parts(body, dots, groups)
