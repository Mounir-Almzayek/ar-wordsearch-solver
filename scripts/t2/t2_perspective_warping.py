"""NumPy-only inverse perspective warping."""

import numpy as np
from t2_homography import transform_points
from t2_interpolation import bilinear_interpolate


def warp_perspective(
    image: np.ndarray,
    H_inv: np.ndarray,
    width: int = 320,
    height: int = 320,
) -> np.ndarray:
    """Rectify an image using inverse homography and bilinear interpolation."""

    # Validate output dimensions
    if width <= 0 or height <= 0:
        raise ValueError("Output dimensions must be positive")

    # Validate inverse homography
    H_inv = np.asarray(H_inv, dtype=np.float64)

    if H_inv.shape != (3, 3) or not np.isfinite(H_inv).all():
        raise ValueError("Expected a finite 3x3 inverse homography")

    # Generate normalized pixel-center coordinates
    u = (np.arange(width, dtype=np.float64) + 0.5) / width
    v = (np.arange(height, dtype=np.float64) + 0.5) / height

    # Create the destination coordinate grid
    U, V = np.meshgrid(u, v)

    # Convert the grid into (N, 2) coordinates
    destination = np.column_stack((U.ravel(), V.ravel()))

    # Map destination coordinates into the original image
    source = transform_points(
        destination,
        H_inv,
    )

    # Estimate pixel values using bilinear interpolation
    pixels = bilinear_interpolate(
        image,
        source,
    )

    # Determine output image shape
    shape = (height, width) + image.shape[2:]

    # Convert interpolated values to uint8
    rectified = np.clip(
        np.rint(pixels),
        0,
        255,
    ).astype(np.uint8)

    # Reconstruct the rectified image
    return rectified.reshape(shape)
