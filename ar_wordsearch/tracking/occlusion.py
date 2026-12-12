"""Conservative canonical-grid change mask using classical image processing."""

from dataclasses import dataclass

import cv2
import numpy as np

from .models import GrayImage


@dataclass(frozen=True)
class OcclusionConfig:
    residual_threshold: float = 28.0
    edge_threshold: float = 22.0
    smoothing_sigma: float = 2.0
    max_coverage: float = 0.45
    cell_hidden_fraction: float = 0.12
    structure_correlation: float = 0.72
    local_change_correlation: float = 0.92
    min_structure_std: float = 8.0

    def __post_init__(self) -> None:
        if min(self.residual_threshold, self.edge_threshold, self.smoothing_sigma) <= 0:
            raise ValueError("Invalid occlusion thresholds")
        if not 0 < self.cell_hidden_fraction <= self.max_coverage <= 1:
            raise ValueError("Invalid occlusion coverage")
        if not 0 < self.structure_correlation < self.local_change_correlation <= 1:
            raise ValueError("Invalid structure thresholds")
        if self.min_structure_std <= 0:
            raise ValueError("Invalid reference texture threshold")


@dataclass(frozen=True)
class OcclusionEstimate:
    """True means possibly covered; invalid means the overlay must not trust the mask."""

    mask_g: np.ndarray
    coverage: float
    valid: bool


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


def _cell_structure(
    reference: GrayImage, current: GrayImage, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Local correlation is invariant to positive affine illumination changes."""
    rows, cols = shape
    h, w = reference.shape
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


def estimate_occlusion(
    reference: GrayImage,
    current: GrayImage,
    grid_shape: tuple[int, int],
    config: OcclusionConfig | None = None,
) -> OcclusionEstimate:
    """Estimate a possible occluder from photometric and local edge changes.

    Inputs must share orientation and pose. Broad change is ambiguous, not proof
    of occlusion or of a new puzzle; the caller must withhold the overlay.
    """
    cfg = config or OcclusionConfig()
    residual = normalized_difference(reference, current)
    rows, cols = grid_shape
    height, width = reference.shape
    if min(rows, cols) < 1 or height % rows or width % cols:
        raise ValueError("Invalid canonical grid dimensions")
    cell_h, cell_w = height // rows, width // cols
    ref_edge = cv2.Laplacian(reference, cv2.CV_32F)
    cur_edge = cv2.Laplacian(current, cv2.CV_32F)
    edge_delta = cv2.GaussianBlur(np.abs(ref_edge - cur_edge), (0, 0), sigmaX=cfg.smoothing_sigma)
    residual = cv2.GaussianBlur(residual, (0, 0), sigmaX=cfg.smoothing_sigma)
    changed = (residual >= cfg.residual_threshold) & (edge_delta >= cfg.edge_threshold)
    radius = max(1, round(min(reference.shape) / 160))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    mask = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    mask = cv2.dilate(mask, kernel)
    # Fill enclosed regions to suppress overlays inside a detected occluder.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(mask, contours, -1, 1, cv2.FILLED)
    # Hide the entire affected cell rather than drawing through an occluder's interior.
    fractions = mask.reshape(rows, cell_h, cols, cell_w).mean(axis=(1, 3))
    correlation, reference_std = _cell_structure(reference, current, grid_shape)
    textured = reference_std >= cfg.min_structure_std
    structural_loss = textured & (correlation < cfg.structure_correlation)
    # A preserved glyph pattern under dimmer light is not an opaque object.
    # Strong local pixel evidence still protects flat or uninformative cells.
    local_change = fractions >= cfg.cell_hidden_fraction
    hidden = structural_loss | (local_change & (~textured | (correlation < cfg.local_change_correlation)))
    result = hidden.repeat(cell_h, axis=0).repeat(cell_w, axis=1)
    coverage = float(result.mean())
    return OcclusionEstimate(result, coverage, coverage <= cfg.max_coverage)


def visible_cells(
    estimate: OcclusionEstimate,
    rows: int,
    cols: int,
    cell_px: int,
    config: OcclusionConfig | None = None,
) -> np.ndarray:
    """Convert a canonical pixel mask into a conservative per-cell reading gate."""
    if min(rows, cols, cell_px) < 1:
        raise ValueError("Invalid cell dimensions")
    if estimate.mask_g.shape != (rows * cell_px, cols * cell_px):
        raise ValueError("Mask shape does not match canonical grid")
    if not estimate.valid:
        return np.zeros((rows, cols), dtype=bool)
    cfg = config or OcclusionConfig()
    fractions = estimate.mask_g.reshape(rows, cell_px, cols, cell_px).mean(axis=(1, 3))
    return fractions < cfg.cell_hidden_fraction
