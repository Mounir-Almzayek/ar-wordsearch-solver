"""Solution layer drawn once in the canonical grid G. Local types pending contract approval."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

Color = tuple[int, int, int]

# BGR. Gray is reserved for missing words in the status bar.
PALETTE: tuple[Color, ...] = (
    (60, 60, 255),
    (255, 144, 30),
    (60, 200, 60),
    (0, 165, 255),
    (220, 60, 200),
    (220, 200, 0),
    (0, 215, 255),
    (180, 105, 255),
    (240, 130, 150),
    (90, 200, 170),
)
_SHIFT = 4  # fractional bits of OpenCV drawing coordinates


class Hit(Protocol):
    """Ordered (row, col) cells in the same axes as the tracked grid G."""

    path: Sequence[tuple[int, int]]


class Result(Protocol):
    """Structural view of the search engine output for one input word."""

    word: str
    status: str
    hits: Sequence[Hit]


@dataclass(frozen=True)
class CanvasConfig:
    """Stroke sizes are fractions of a cell; opacities are 0..1."""

    thickness: float = 0.62
    opacity: float = 0.45
    uncertain_thickness: float = 0.44  # hollow part of an UNCERTAIN stroke
    uncertain_fill: float = 0.12

    def __post_init__(self) -> None:
        if not 0 < self.uncertain_thickness < self.thickness <= 1:
            raise ValueError("Expected 0 < uncertain_thickness < thickness <= 1")
        if not 0 <= self.uncertain_fill < self.opacity <= 1:
            raise ValueError("Expected 0 <= uncertain_fill < opacity <= 1")


@dataclass(frozen=True)
class Overlay:
    """Read-only uint8 [R*p, C*p, 4]: BGR already multiplied by alpha, then alpha."""

    bgra: np.ndarray
    shape: tuple[int, int]
    cell_px: int


def word_colors(words: Iterable[str]) -> dict[str, Color]:
    """Give each distinct word one color, by its position in the word list."""
    distinct = tuple(dict.fromkeys(words))
    if len(distinct) > len(PALETTE):
        raise ValueError(f"Expected at most {len(PALETTE)} distinct words")
    return dict(zip(distinct, PALETTE))


def cell_center(row: int, col: int, cell_px: int) -> tuple[float, float]:
    """Return (x, y) in raster coordinates, where integer values are pixel centers."""
    return (col + 0.5) * cell_px - 0.5, (row + 0.5) * cell_px - 0.5


def _stroke(size: tuple[int, int], hits: Sequence[Hit], cell_px: int, width: float) -> np.ndarray:
    """Antialiased 0..255 mask of all paths of one word, with round ends."""
    mask = np.zeros(size, np.uint8)
    thickness = max(1, round(width * cell_px))
    for hit in hits:
        centers = np.array([cell_center(r, c, cell_px) for r, c in hit.path])
        points = np.rint(centers * (1 << _SHIFT)).astype(np.int32)
        if len(points) == 1:  # polylines draws nothing for a single point
            radius = round(thickness / 2 * (1 << _SHIFT))
            cv2.circle(mask, points[0].tolist(), radius, 255, cv2.FILLED, cv2.LINE_AA, _SHIFT)
        else:
            cv2.polylines(mask, [points], False, 255, thickness, cv2.LINE_AA, _SHIFT)
    return mask


def draw_overlay(
    results: Sequence[Result],
    shape: tuple[int, int],
    cell_px: int,
    config: CanvasConfig = CanvasConfig(),
) -> Overlay:
    """Draw EXACT words as filled strokes and UNCERTAIN words as outlined ones."""
    rows, cols = shape
    if min(rows, cols, cell_px) < 1:
        raise ValueError("Expected positive grid dimensions")
    size = rows * cell_px, cols * cell_px
    color = np.zeros((*size, 3), np.float32)
    alpha = np.zeros((*size, 1), np.float32)
    colors = word_colors(result.word for result in results)
    drawn = set()
    for result in results:
        if result.status not in ("EXACT", "UNCERTAIN", "NOT_FOUND"):
            raise ValueError(f"Unknown word status {result.status!r}")
        if result.status == "NOT_FOUND" or result.word in drawn:
            continue
        drawn.add(result.word)
        for hit in result.hits:
            if not hit.path or any(not (0 <= r < rows and 0 <= c < cols) for r, c in hit.path):
                raise ValueError(f"Path of {result.word!r} is empty or outside the grid")
        stroke = _stroke(size, result.hits, cell_px, config.thickness)
        x, y, w, h = cv2.boundingRect(stroke)
        box = slice(y, y + h), slice(x, x + w)
        a = stroke[box] * (config.opacity / 255)
        if result.status == "UNCERTAIN":
            inner = _stroke(size, result.hits, cell_px, config.uncertain_thickness)[box] / 255
            a = np.minimum(a, config.opacity * (1 - inner) + config.uncertain_fill * inner)
        a = a[..., None].astype(np.float32)
        color[box] = np.float32(colors[result.word]) * a + color[box] * (1 - a)
        alpha[box] = a + alpha[box] * (1 - a)
    bgra = cv2.convertScaleAbs(cv2.merge((color, alpha * 255)))
    bgra.setflags(write=False)
    return Overlay(bgra, (rows, cols), cell_px)
