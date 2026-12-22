"""Reference-based image metrics and deterministic grayscale degradations."""

from collections.abc import Iterator
from math import cos, log10, radians, sin

import cv2
import numpy as np
from numpy.typing import NDArray

Gray = NDArray[np.uint8]


def psnr(reference: Gray, candidate: Gray) -> float:
    """Peak signal-to-noise ratio in dB for aligned 8-bit grayscale images."""
    if (
        reference.shape != candidate.shape
        or reference.ndim != 2
        or not reference.size
        or reference.dtype != np.uint8
        or candidate.dtype != np.uint8
    ):
        raise ValueError("PSNR requires matching nonempty uint8 grayscale images")
    mse = float(np.mean((reference.astype(np.float64) - candidate) ** 2))
    return 10 * log10(255**2 / mse) if mse else float("inf")


def cell_accuracy(truth: str, predicted: str) -> float:
    """Row-major accuracy in [0,1]. Count unknown predictions (?) as errors."""
    if not truth.isascii() or not truth.isalpha() or len(truth) != len(predicted):
        raise ValueError("Supply one predicted symbol for every labeled cell")
    if not predicted.isascii() or any(
        ch not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ?" for ch in predicted.upper()
    ):
        raise ValueError("Predictions must use A-Z or ?")
    return sum(a == b for a, b in zip(truth.upper(), predicted.upper())) / len(truth)


def motion_blur(gray: Gray, length: int, angle: float) -> Gray:
    """Convolve with a centered normalized line. Angle in clockwise degrees."""
    if length < 3 or length % 2 == 0:
        raise ValueError("Expected odd motion kernel length >= 3")
    mid = length // 2
    x, y = round(mid * cos(radians(angle))), round(mid * sin(radians(angle)))
    kernel = np.zeros((length, length), np.float32)
    cv2.line(kernel, (mid - x, mid - y), (mid + x, mid + y), 1)
    return cv2.filter2D(gray, -1, kernel / kernel.sum())


def variants(gray: Gray, seed: int) -> Iterator[tuple[str, Gray]]:
    """Yield a baseline and independent perturbations of the same reference."""
    rng = np.random.default_rng(seed)
    yield "clean", gray
    yield "gaussian", np.clip(gray + rng.normal(0, 15, gray.shape), 0, 255).round().astype(np.uint8)
    impulse = gray.copy()
    mask = rng.random(gray.shape)
    impulse[mask < 0.015] = 0
    impulse[mask > 0.985] = 255
    yield "salt_pepper", impulse
    for length in (7, 15):
        for angle in (0, 45, 90):
            yield f"motion_{length}_{angle}", motion_blur(gray, length, angle)
    yield "shadow", (gray * np.linspace(0.35, 1, gray.shape[1])).round().astype(np.uint8)
