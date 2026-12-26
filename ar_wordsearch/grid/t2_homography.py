import numpy as np


def normalize_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center points and scale their mean distance from the origin to sqrt(2)."""
    center = points.mean(axis=0)
    offsets = points - center
    mean_distance = np.linalg.norm(offsets, axis=1).mean()
    if mean_distance <= 1e-12:
        raise ValueError("Coincident points")
    scale = np.sqrt(2.0) / mean_distance
    transform = np.array(
        [
            [scale, 0, -scale * center[0]],
            [0, scale, -scale * center[1]],
            [0, 0, 1.0],
        ]
    )
    return offsets * scale, transform


def transform_points(points: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Map (N, 2) Cartesian points using a 3x3 homography; return float64 points."""
    points = np.asarray(points, dtype=np.float64)
    homogeneous = np.column_stack((points, np.ones(len(points))))
    mapped = homogeneous @ H.T
    w = mapped[:, 2]
    tolerance = 1e-12 * np.linalg.norm(H[2]) * np.linalg.norm(homogeneous, axis=1)
    if not np.all(np.isfinite(mapped)) or np.any(np.abs(w) <= tolerance):
        raise ValueError("Invalid homogeneous coordinates")
    return mapped[:, :2] / w[:, None]


def compute_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute a float64 3x3 homography from four corresponding point pairs."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if (
        src.shape != (4, 2)
        or dst.shape != (4, 2)
        or not np.isfinite(src).all()
        or not np.isfinite(dst).all()
    ):
        raise ValueError("Expected four finite point pairs")

    source, Ts = normalize_points(src)
    target, Td = normalize_points(dst)
    A = np.zeros((8, 9), dtype=np.float64)
    for i, ((x, y), (u, v)) in enumerate(zip(source, target)):
        A[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y, -u]
        A[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y, -v]

    _, s, Vt = np.linalg.svd(A, full_matrices=True)
    if s[-1] <= 1e-10 * s[0]:
        raise ValueError("Degenerate correspondences")
    Hn = Vt[-1].reshape(3, 3)
    if np.linalg.matrix_rank(Hn) < 3:
        raise ValueError("Singular homography")
    H = np.linalg.inv(Td) @ Hn @ Ts
    H /= np.linalg.norm(H)
    return H
