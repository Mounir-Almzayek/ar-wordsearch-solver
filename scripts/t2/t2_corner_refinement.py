import cv2 as cv
import numpy as np


def refine_corners(
    gray: np.ndarray,
    corners: np.ndarray,
    window_size: int = 5,
    max_shift: float = 5.0,
) -> np.ndarray:
    """Refine full-resolution ordered corners, retaining valid originals on failure."""
    original = corners.astype(np.float32).copy()
    height, width = gray.shape
    margin = window_size + 1
    x, y = original.T
    if (
        min(height, width) < 2 * window_size + 5
        or np.any(x < margin)
        or np.any(x >= width - margin)
        or np.any(y < margin)
        or np.any(y >= height - margin)
    ):
        return original
    refined = original.copy().reshape(4, 1, 2)
    criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    cv.cornerSubPix(gray, refined, (window_size, window_size), (-1, -1), criteria)
    refined = refined.reshape(4, 2)
    if not np.all(np.isfinite(refined)):
        return original
    if np.any(np.linalg.norm(refined - original, axis=1) > max_shift):
        return original
    if np.any(refined < 0) or np.any(refined >= np.array([width, height])):
        return original
    if not cv.isContourConvex(refined) or cv.contourArea(refined, oriented=True) <= 0:
        return original
    return refined
