"""Calibrate a fixed bright camera overlay from varied frames at one resolution."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .source import IMAGE_TYPES, Image

MIN_SAMPLES = 7
MAX_SAMPLES = 21
CONTRAST = 16
PADDING = 8


def _contrast(gray: Image) -> np.ndarray:
    """Signed difference from the local background on uint8 grayscale pixels."""
    return cv2.subtract(gray, cv2.medianBlur(gray, 9), dtype=cv2.CV_16S)


@dataclass(frozen=True)
class Watermark:
    """Static stroke mask in a padded subregion of the original camera frame."""

    shape: tuple[int, int]
    region: tuple[slice, slice]
    strokes: Image

    def remove(self, bgr: Image) -> Image:
        """Repair a copy, returning the original unchanged if the overlay is absent."""
        if bgr.shape[:2] != self.shape:
            raise ValueError("Watermark calibration and camera resolution differ. Recalibrate.")
        patch = bgr[self.region]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        contrast = _contrast(gray)
        # A camera switch or a missing overlay must not leave a ghost mask.
        if np.median(contrast[self.strokes != 0]) < CONTRAST / 2:
            return bgr
        # Cover the faint compression halo, protecting nearby dark letter strokes.
        fringe = cv2.dilate(self.strokes, None)
        fringe[contrast < -10] = 0
        mask = cv2.bitwise_or(self.strokes, fringe)
        cleaned = bgr.copy()
        cleaned[self.region] = cv2.inpaint(patch, mask, 2, cv2.INPAINT_NS)
        return cleaned


def calibrate_watermark(folder: Path) -> Watermark:
    """Find persistent thin highlights using photos with different paper positions."""
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES)
    if len(paths) < MIN_SAMPLES:
        raise ValueError(f"Need at least {MIN_SAMPLES} varied watermark samples in {folder}")
    # Bound startup time and memory even when the capture folder grows.
    indices = np.linspace(0, len(paths) - 1, min(len(paths), MAX_SAMPLES), dtype=int)
    votes = None
    for index in indices:
        path = paths[index]
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Unreadable watermark sample: {path}")
        if votes is None:
            votes = np.zeros_like(gray)
        if gray.shape != votes.shape:
            raise ValueError("Use watermark samples at one resolution")
        votes += _contrast(gray) >= CONTRAST

    assert votes is not None
    # Ignore isolated bright noise. Only accept a sparse horizontal line of text.
    persistent = (votes > len(indices) // 2).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(persistent)
    keep = stats[:, cv2.CC_STAT_AREA] >= 6
    keep[0] = False
    strokes = keep[labels].astype(np.uint8) * 255
    x, y, w, h = cv2.boundingRect(strokes)
    height, width = strokes.shape
    if (
        np.count_nonzero(keep) < 3
        or w < 3 * h
        or h > height / 5
        or cv2.countNonZero(strokes) > strokes.size * 0.02
    ):
        raise ValueError(
            "No isolated bright watermark found. Use varied scenes with the same overlay."
        )
    region = (
        slice(max(0, y - PADDING), min(height, y + h + PADDING)),
        slice(max(0, x - PADDING), min(width, x + w + PADDING)),
    )
    return Watermark((height, width), region, strokes[region].copy())
