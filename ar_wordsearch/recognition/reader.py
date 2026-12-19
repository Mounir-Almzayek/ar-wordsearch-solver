"""Local T3 types until the team approves shared contracts."""

from dataclasses import dataclass
from pathlib import Path
from string import ascii_uppercase
from typing import Protocol

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "assets/templates"
FONTS = ("DejaVuSans-Bold", "DejaVuSerif", "DejaVuSansMono-BoldOblique", "STIXGeneral")
SIZE = 32
PADDING = 2


class Cell(Protocol):
    row: int
    col: int
    bounds_g: tuple[int, int, int, int]


@dataclass(frozen=True)
class Candidate:
    char: str
    score: float


@dataclass(frozen=True)
class CellReading:
    candidates: tuple[Candidate, ...] = ()
    confidence: float = 0.0

    @property
    def valid(self) -> bool:
        return bool(self.candidates)

    @property
    def char(self) -> str | None:
        return self.candidates[0].char if self.valid else None


@dataclass(frozen=True)
class Glyph:
    mask: np.ndarray
    aspect: float
    holes: int
    stem: float


@dataclass(frozen=True)
class Settings:
    min_contrast: int = 20
    min_height: float = 0.22
    min_area: float = 0.012
    min_score: float = 0.42
    stem_penalty: float = 0.16
    hole_penalty: float = 0.07
    aspect_penalty: float = 0.12
    clear_margin: float = 0.15
    max_shift: int = 2
    refine_below: float | None = 0.30  # None searches all offsets immediately

    def __post_init__(self) -> None:
        if self.refine_below is not None and not 0 <= self.refine_below <= 1:
            raise ValueError("refine_below must be in [0, 1] or None")
        if (
            isinstance(self.max_shift, bool)
            or not isinstance(self.max_shift, int)
            or not 0 <= self.max_shift <= PADDING
        ):
            raise ValueError(f"max_shift must be an integer from 0 to {PADDING}")


def _gray(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8 or not image.size:
        raise ValueError("Expected nonempty uint8 image")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError("Expected grayscale or BGR")


def extract(image: np.ndarray, config: Settings = Settings()) -> Glyph | None:
    """Isolate a dark glyph in a read-only uint8 grayscale or BGR cell."""
    gray = _gray(image)
    h, w = gray.shape
    if min(h, w) < 8 or np.ptp(gray) < config.min_contrast:
        return None
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    parts = []
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if x == 0 or y == 0 or x + bw == w or y + bh == h:
            continue
        if area >= config.min_area * h * w and bh >= config.min_height * h:
            parts.append(i)
    if len(parts) != 1:
        return None
    i = parts[0]
    x, y, bw, bh, _ = stats[i]
    crop = (labels[y : y + bh, x : x + bw] == i).astype(np.uint8) * 255
    contours, hierarchy = cv2.findContours(crop, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = sum(
        1
        for c, info in zip(contours, hierarchy[0])
        if info[3] >= 0 and cv2.contourArea(c) > bh * bw * 0.01
    )
    scale = (SIZE - 2 * PADDING) / max(bw, bh)
    nw, nh = max(1, round(bw * scale)), max(1, round(bh * scale))
    mask = np.zeros((SIZE, SIZE), np.uint8)
    left, top = (SIZE - nw) // 2, (SIZE - nh) // 2
    mask[top : top + nh, left : left + nw] = cv2.resize(
        crop, (nw, nh), interpolation=cv2.INTER_AREA
    )
    stem = float(crop[:, : max(1, bw // 3)].mean(axis=0).max() / 255)
    return Glyph(mask, float(bw / bh), holes, stem)


class Reader:
    """Load once per pipeline, then reuse across stable frames."""

    def __init__(self, root: Path = ROOT, config: Settings = Settings()):
        self.config = config
        glyphs = []
        for font in FONTS:
            for char in ascii_uppercase:
                path = root / font / f"{char}.png"
                raw = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
                glyph = extract(raw, config) if raw is not None else None
                if glyph is None:
                    raise ValueError(f"Bad template {path}")
                glyphs.append(glyph)
        self.templates = tuple(g.mask for g in glyphs)
        self.aspects = np.array([g.aspect for g in glyphs])
        self.stems = np.array([g.stem for g in glyphs])
        self.holes = np.array([g.holes for g in glyphs])

    def _match_scores(self, mask: np.ndarray) -> np.ndarray:
        """Maximize correlation over shifts in both axes of the normalized mask."""
        r = self.config.max_shift
        # The glyph already has PADDING clear pixels, so no search window cuts ink.
        search = cv2.copyMakeBorder(mask, r, r, r, r, cv2.BORDER_CONSTANT, value=0)
        return np.array(
            [cv2.matchTemplate(search, t, cv2.TM_CCOEFF_NORMED).max() for t in self.templates],
            dtype=float,
        )

    def _fixed_scores(self, mask: np.ndarray) -> np.ndarray:
        """Original single-position correlation without padding."""
        return np.array(
            [cv2.matchTemplate(mask, t, cv2.TM_CCOEFF_NORMED)[0, 0] for t in self.templates],
            dtype=float,
        )

    def read_cell(self, image: np.ndarray) -> CellReading:
        """Return distinct top three letters or an empty reading."""
        g = extract(image, self.config)
        if g is None:
            return CellReading()
        threshold = self.config.refine_below
        if not self.config.max_shift or threshold is not None:
            first = self._rank(g, self._fixed_scores(g.mask))
            if not self.config.max_shift or first.confidence >= threshold:
                return first
        return self._rank(g, self._match_scores(g.mask))

    def _rank(self, g: Glyph, scores: np.ndarray) -> CellReading:
        scores -= self.config.stem_penalty * np.abs(self.stems - g.stem)
        scores -= self.config.hole_penalty * np.abs(self.holes - g.holes)
        scores -= self.config.aspect_penalty * np.abs(self.aspects - g.aspect)
        best = scores.reshape(len(FONTS), 26).max(axis=0)
        order = np.argsort(-best)[:3]
        first, second = best[order[:2]]
        if first < self.config.min_score:
            return CellReading()
        candidates = tuple(Candidate(ascii_uppercase[i], float(best[i])) for i in order)
        confidence = first * min(1.0, (first - second) / self.config.clear_margin)
        return CellReading(candidates, float(np.clip(confidence, 0, 1)))

    def read(
        self, grid: np.ndarray, cells: list[Cell], occluded: np.ndarray | None = None
    ) -> np.ndarray:
        """Read G into an object matrix. True pixels in a valid bool G mask veto cells."""
        gray = _gray(grid)
        h, w = gray.shape
        if occluded is not None and (occluded.dtype != np.bool_ or occluded.shape != gray.shape):
            raise ValueError("Expected a bool mask matching G")
        if not cells:
            raise ValueError("Missing cells")
        shape = (max(c.row for c in cells) + 1, max(c.col for c in cells) + 1)
        if shape[0] * shape[1] != len(cells):
            raise ValueError("Incomplete cell map")
        readings = np.full(shape, None, dtype=object)
        for c in cells:
            x, y, right, bottom = c.bounds_g
            if not (0 <= x < right <= w and 0 <= y < bottom <= h):
                raise ValueError("Invalid bounds in G")
            if min(c.row, c.col) < 0 or readings[c.row, c.col] is not None:
                raise ValueError("Invalid cell index")
            hidden = occluded is not None and occluded[y:bottom, x:right].any()
            readings[c.row, c.col] = (
                CellReading() if hidden else self.read_cell(gray[y:bottom, x:right])
            )
        return readings
