"""NumPy-only bilinear interpolation."""

import numpy as np


def bilinear_interpolate(
    image: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    """Sample grayscale or BGR images at fractional x, y coordinates."""

    # Validate image dimensions
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
        raise ValueError("Expected a grayscale or BGR image")

    height, width = image.shape[:2]

    if image.dtype != np.uint8 or height == 0 or width == 0:
        raise ValueError("Expected a nonempty uint8 image")

    # Convert coordinates to floating-point values
    points = np.asarray(points, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Expected (N, 2) x,y coordinates")

    # Extract coordinates
    x, y = points.T

    # Identify valid coordinates
    valid = (
        np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    )

    # Initialize output
    output = np.zeros(
        (len(points),) + image.shape[2:],
        dtype=np.float64,
    )

    x = x[valid]
    y = y[valid]

    # Identify neighboring pixels
    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)

    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)

    # Calculate fractional distances
    dx = x - x0
    dy = y - y0

    # Support color images
    if image.ndim == 3:
        dx = dx[:, None]
        dy = dy[:, None]

    # Horizontal interpolation
    top = (1 - dx) * image[y0, x0] + dx * image[y0, x1]

    bottom = (1 - dx) * image[y1, x0] + dx * image[y1, x1]

    # Vertical interpolation
    output[valid] = (1 - dy) * top + dy * bottom

    return output
