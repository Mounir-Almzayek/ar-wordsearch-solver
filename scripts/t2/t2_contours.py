import cv2 as cv
import numpy as np


def extract_contours(binary: np.ndarray) -> tuple:
    """Extract contours from a uint8 binary image (H, W)."""
    return cv.findContours(binary, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
