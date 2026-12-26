"""Rectify via OpenCV using T2's continuous cell-boundary coordinates."""

import cv2
import numpy as np


def warp_perspective(
    image: np.ndarray, H_inv: np.ndarray, width: int = 320, height: int = 320
) -> np.ndarray:
    """Map destination pixel centers to source pixels using inverse homography."""
    if width <= 0 or height <= 0:
        raise ValueError("Output dimensions must be positive")
    H_inv = np.asarray(H_inv, dtype=np.float64)
    if H_inv.shape != (3, 3) or not np.isfinite(H_inv).all():
        raise ValueError("Expected a finite 3x3 inverse homography")
    if (
        image.dtype != np.uint8
        or not image.size
        or image.ndim not in (2, 3)
        or (image.ndim == 3 and image.shape[2] != 3)
    ):
        raise ValueError("Expected a nonempty uint8 grayscale or BGR image")
    centers_to_normalized = np.array(
        [[1 / width, 0, 0.5 / width], [0, 1 / height, 0.5 / height], [0, 0, 1]], dtype=np.float64
    )
    return cv2.warpPerspective(
        image,
        H_inv @ centers_to_normalized,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
    )
