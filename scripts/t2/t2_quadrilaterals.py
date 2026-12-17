import cv2 as cv
import numpy as np


def find_quadrilaterals(
    contours: tuple,
    image_area: int,
    min_area_ratio: float = 0.02,
    epsilon_ratio: float = 0.02,
) -> list[np.ndarray]:
    """Extract large convex quadrilateral candidates."""
    candidates = []
    for contour in contours:
        if cv.contourArea(contour) < min_area_ratio * image_area:
            continue
        perimeter = cv.arcLength(contour, True)
        approximation = cv.approxPolyDP(contour, epsilon_ratio * perimeter, True)
        if len(approximation) != 4 or not cv.isContourConvex(approximation):
            continue
        candidates.append(approximation)
    return candidates
