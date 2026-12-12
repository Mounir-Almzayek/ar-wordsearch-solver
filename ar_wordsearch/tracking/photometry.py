"""Shared illumination-invariant image comparison on aligned canonical grids."""

import cv2
import numpy as np

from .models import GrayImage


def _check_pair(reference: GrayImage, current: GrayImage) -> None:
    if (
        reference.shape != current.shape
        or reference.ndim != 2
        or reference.dtype != np.uint8
        or current.dtype != np.uint8
        or min(reference.shape) < 8
    ):
        raise ValueError("Expected aligned uint8 canonical grayscale grids")


def normalized_difference(reference: GrayImage, current: GrayImage) -> np.ndarray:
    """Remove smooth additive illumination differences, not high-frequency structure."""
    _check_pair(reference, current)
    delta = current.astype(np.float32) - reference.astype(np.float32)
    # Box filtering estimates smooth illumination at constant cost per pixel.
    width = max(7, 2 * round(min(reference.shape) / 12) + 1)
    background = cv2.blur(delta, (width, width))
    return np.abs(delta - background)


def cell_structure(
    reference: GrayImage, current: GrayImage, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Local correlation is invariant to positive affine illumination changes."""
    _check_pair(reference, current)
    rows, cols = shape
    h, w = reference.shape
    if min(rows, cols) < 1 or h % rows or w % cols:
        raise ValueError("Invalid canonical grid dimensions")
    ch, cw = h // rows, w // cols

    def cells(image: GrayImage) -> np.ndarray:
        softened = cv2.GaussianBlur(image, (3, 3), 0.8).astype(np.float32)
        blocks = softened.reshape(rows, ch, cols, cw).transpose(0, 2, 1, 3)
        return blocks.reshape(rows, cols, -1)

    ref = cells(reference)
    cur = cells(current)
    ref -= ref.mean(axis=-1, keepdims=True)
    cur -= cur.mean(axis=-1, keepdims=True)
    ref_std = np.sqrt(np.mean(ref * ref, axis=-1))
    cur_std = np.sqrt(np.mean(cur * cur, axis=-1))
    covariance = np.mean(ref * cur, axis=-1)
    correlation = covariance / np.maximum(ref_std * cur_std, 1e-6)
    return correlation, ref_std
