"""Full-resolution processing and a separate detection view. Never modify raw pixels."""

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from .source import FramePacket, Image
from .watermark import Watermark

FILTERS = ("none", "gaussian", "median", "bilateral")
THRESHOLDS = ("otsu", "adaptive")
QUALITY_WIDTH = 320


@dataclass(frozen=True)
class Settings:
    """Initial parameters. cell_px estimates one cell width in the full image."""

    width: int = 640
    noise_filter: str = "none"
    kernel: int = 3
    clahe: bool = False
    threshold: str = "otsu"
    cell_px: int = 30
    adaptive_c: float = 7
    bilateral_sigma: float = 50
    clip_limit: float = 2
    watermark: Watermark | None = None

    def __post_init__(self) -> None:
        if self.width < 1 or self.cell_px < 1 or self.kernel not in (3, 5):
            raise ValueError("Expected positive width and cell size, kernel 3 or 5")
        if self.noise_filter not in FILTERS or self.threshold not in THRESHOLDS:
            raise ValueError("Unknown filter or threshold")
        if (
            not np.isfinite([self.adaptive_c, self.bilateral_sigma, self.clip_limit]).all()
            or min(self.bilateral_sigma, self.clip_limit) <= 0
        ):
            raise ValueError("Expected finite parameters and positive sigma and clip limit")


@dataclass(frozen=True)
class Processed:
    """Read-only uint8 planes [H,W], 0..255. Binary ink is 255 in F, small is in D."""

    gray_full: Image
    gray_small: Image
    binary: Image
    scale_x: float
    scale_y: float
    quality: float
    timings_ms: dict[str, float | None]
    cleaned_bgr: Image | None = None

    def to_full(self, x: float, y: float) -> tuple[float, float]:
        """Map a continuous detection point back to the original frame."""
        return x / self.scale_x, y / self.scale_y

    def to_small(self, x: float, y: float) -> tuple[float, float]:
        """Map original coordinates using actual rounded dimensions."""
        return x * self.scale_x, y * self.scale_y


def denoise(gray: Image, settings: Settings) -> Image:
    """Apply one filter to a grayscale plane. Disabled filter returns input unchanged."""
    size = settings.kernel
    if settings.noise_filter == "gaussian":
        return cv2.GaussianBlur(gray, (size, size), 0)
    if settings.noise_filter == "median":
        return cv2.medianBlur(gray, size)
    if settings.noise_filter == "bilateral":
        return cv2.bilateralFilter(gray, size, settings.bilateral_sigma, settings.bilateral_sigma)
    return gray


def ink_mask(gray: Image, settings: Settings) -> Image:
    """Threshold dark letters on light paper. Adaptive window spans about one cell."""
    if settings.threshold == "otsu":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    block = max(3, settings.cell_px | 1)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, settings.adaptive_c
    )


def sharpness(gray: Image) -> float:
    """Laplacian variance on the central square at fixed scale. No pass/fail cutoff."""
    h, w = gray.shape
    side = min(h, w) // 2 or 1
    y, x = (h - side) // 2, (w - side) // 2
    roi = gray[y : y + side, x : x + side]
    scaled = cv2.resize(roi, (QUALITY_WIDTH, QUALITY_WIDTH), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(scaled, cv2.CV_32F).var())


def preprocess(packet: FramePacket, settings: Settings = Settings()) -> Processed:
    """Keep the raw packet, returning normalized full gray, mask and detection gray."""
    bgr = packet.bgr
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size:
        raise ValueError("Expected nonempty uint8 BGR image")
    timings: dict[str, float | None] = {
        "watermark": None,
        "filter": None,
        "clahe": None,
        "resize": None,
    }
    if settings.watermark is not None:
        start = perf_counter()
        bgr = settings.watermark.remove(bgr)
        timings["watermark"] = (perf_counter() - start) * 1000
    cleaned = bgr if bgr is not packet.bgr else None
    start = perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    timings["gray"] = (perf_counter() - start) * 1000
    start = perf_counter()
    quality = sharpness(gray)
    timings["quality"] = (perf_counter() - start) * 1000
    if settings.noise_filter != "none":
        start = perf_counter()
        gray = denoise(gray, settings)
        timings["filter"] = (perf_counter() - start) * 1000
    if settings.clahe:
        start = perf_counter()
        gray = cv2.createCLAHE(clipLimit=settings.clip_limit).apply(gray)
        timings["clahe"] = (perf_counter() - start) * 1000
    start = perf_counter()
    binary = ink_mask(gray, settings)
    timings["threshold"] = (perf_counter() - start) * 1000
    h, w = gray.shape
    small = gray
    if w > settings.width:
        start = perf_counter()
        size = settings.width, max(1, round(h * settings.width / w))
        small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        timings["resize"] = (perf_counter() - start) * 1000
    return Processed(
        gray, small, binary, small.shape[1] / w, small.shape[0] / h, quality, timings, cleaned
    )
