"""Classical two-stage reader: shape of body, then detached mark evidence."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.alphabet import ARABIC
from ar_wordsearch.one_thread import ACTIVE as ONE_THREAD
from ar_wordsearch.recognition.reader import Candidate, CellReading, Reader

from .segmentation import segment
from .templates import FAMILIES, ROOT

SIZE = 40


def _dot_products(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Compare normalized rows without starting extra BLAS threads."""
    if ONE_THREAD:
        return first @ second.T
    return cv2.gemm(first, second, 1, None, 0, flags=cv2.GEMM_2_T)


def _normalized(mask: np.ndarray) -> np.ndarray:
    points = cv2.findNonZero(mask)
    if points is None:
        return np.zeros((SIZE, SIZE), np.float32)
    x, y, w, h = cv2.boundingRect(points)
    scale = (SIZE - 4) / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    out = np.zeros((SIZE, SIZE), np.float32)
    left, top = (SIZE - nw) // 2, (SIZE - nh) // 2
    out[top : top + nh, left : left + nw] = (
        cv2.resize(mask[y : y + h, x : x + w], (nw, nh), interpolation=cv2.INTER_AREA) / 255.0
    )
    return out


def _unit(a: np.ndarray) -> np.ndarray:
    flat = a.reshape(-1)
    centered = flat - flat.mean()
    return centered / max(float(np.linalg.norm(centered)), 1e-6)


@dataclass(frozen=True)
class Glyph:
    body: np.ndarray
    whole: np.ndarray
    dots: np.ndarray
    groups: int
    position: tuple[int, int, int]
    aspect: float


def _describe(image: np.ndarray) -> Glyph | None:
    parts = segment(image)
    if parts is None:
        return None
    x, y, w, h = cv2.boundingRect(parts.body)
    # Relative vertical position of each detached connected component.
    n, _, _, centers = cv2.connectedComponentsWithStats(parts.dots)
    position = [0, 0, 0]
    for _, cy in centers[1:n]:
        position[0 if cy < y else 2 if cy >= y + h else 1] += 1
    # Compare dot locations in coordinates shared by body and dots.
    union = parts.body | parts.dots
    xx, yy, ww, hh = cv2.boundingRect(union)
    dot_map = (
        cv2.resize(
            parts.dots[yy : yy + hh, xx : xx + ww], (SIZE, SIZE), interpolation=cv2.INTER_AREA
        ).astype(np.float32)
        / 255
    )
    return Glyph(
        _unit(_normalized(parts.body)),
        _unit(_normalized(union)),
        dot_map,
        parts.groups,
        tuple(position),
        w / h,
    )


class ArabicReader(Reader):
    """Reuse the cell-map API, but rank Arabic body templates and mark signatures."""

    def __init__(self, root: Path = ROOT, *, families: tuple[str, ...] = FAMILIES) -> None:
        if not families:
            raise ValueError("Expected at least one Arabic template family")
        self.labels: list[str] = []
        glyphs = []
        for family in families:
            for char in ARABIC:
                raw = cv2.imdecode(
                    np.frombuffer((root / family / "full" / f"{char}.png").read_bytes(), np.uint8),
                    0,
                )
                if raw is None:
                    raise ValueError(f"Unreadable Arabic template {family}/{char}")
                # Fixed scale exemplars model sampling of printed isolated letters.
                for side in (128, 64, 48, 36):
                    small = cv2.resize(raw, (side, side), interpolation=cv2.INTER_AREA)
                    sampled = cv2.resize(small, (128, 128), interpolation=cv2.INTER_CUBIC)
                    glyph = _describe(sampled)
                    if glyph is None:
                        if side == 128:
                            raise ValueError(f"Invalid Arabic template {family}/{char}")
                        continue
                    self.labels.append(char)
                    glyphs.append(glyph)
        self.bodies = np.stack([g.body for g in glyphs])
        self.whole = np.stack([g.whole for g in glyphs])
        self.dots = np.stack([g.dots.reshape(-1) for g in glyphs])
        self.groups = np.array([g.groups for g in glyphs])
        self.positions = np.array([g.position for g in glyphs])
        self.aspects = np.array([g.aspect for g in glyphs])
        self.indices = [np.flatnonzero(np.asarray(self.labels) == c) for c in ARABIC]

    def read_cell(self, image: np.ndarray) -> CellReading:
        glyph = _describe(image)
        if glyph is None:
            return CellReading()
        # First rank body shapes; then use dot group count, location and mask.
        body = _dot_products(glyph.body[None], self.bodies)[0] - 0.08 * np.abs(
            np.log(self.aspects / glyph.aspect)
        )
        eligible = body >= max(0.25, float(body.max()) - 0.42)
        dot = glyph.dots.reshape(-1)
        dot_error = np.abs(self.dots - dot).sum(axis=1) / np.maximum(
            self.dots.sum(axis=1) + dot.sum(), 1
        )
        penalty = 0.12 * np.minimum(3, np.abs(self.groups - glyph.groups)) + 0.07 * np.minimum(
            3, np.abs(self.positions - glyph.position).sum(axis=1)
        )
        # The whole-glyph score preserves information when a font joins dots to the body.
        scores = (
            0.58 * body
            + 0.42 * (_dot_products(glyph.whole[None], self.whole)[0])
            - penalty
            - 0.12 * dot_error
        )
        scores[~eligible] = -2
        best = np.array([scores[ids].max() for ids in self.indices])
        order = np.argsort(-best)[:3]
        first, second = best[order[:2]]
        if first < 0.32:
            return CellReading()
        confidence = float(np.clip(first * min(1.0, (first - second) / 0.10), 0, 1))
        return CellReading(tuple(Candidate(ARABIC[i], float(best[i])) for i in order), confidence)
