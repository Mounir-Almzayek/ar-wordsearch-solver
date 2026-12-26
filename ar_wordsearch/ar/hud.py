"""Status bar drawn on the displayed frame, after mirroring so that it stays readable."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.alphabet import ARABIC

from .canvas import Color, Result, word_colors

FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT: Color = (240, 240, 240)
PENDING: Color = (200, 200, 200)
MISSING: Color = (130, 130, 130)
HINT: Color = (110, 235, 255)


@dataclass(frozen=True)
class Status:
    """What the bar reports. results is None until the current puzzle is solved."""

    state: str
    fps: float | None = None
    words: Sequence[str] = ()
    results: Sequence[Result] | None = None
    hint: str = ""
    debug: Sequence[str] = ()


@dataclass(frozen=True)
class Entry:
    """One word label. Pending words are not reported as missing."""

    word: str
    status: str
    color: Color


def entries(status: Status) -> list[Entry]:
    """One entry per distinct word, in list order."""
    colors = word_colors(status.words)
    if status.results is None:
        return [Entry(word, "PENDING", PENDING) for word in colors]
    found = {result.word: result.status for result in status.results}
    if tuple(found) != tuple(colors):  # order also decides the stroke colors
        raise ValueError("Results do not match the word list")
    return [
        Entry(word, found[word], MISSING if found[word] == "NOT_FOUND" else color)
        for word, color in colors.items()
    ]


@lru_cache(maxsize=256)
def arabic_word_mask(word: str, height: int) -> np.ndarray:
    """Render isolated puzzle letters in logical right-to-left order, no new dependency."""
    if not word or any(char not in ARABIC for char in word) or height < 1:
        raise ValueError("Expected Arabic base letters and positive height")
    root = Path(__file__).resolve().parents[2] / "assets/templates/arabic/NotoNaskhArabic/full"
    tiles = []
    for char in reversed(word):
        raw = cv2.imdecode(np.frombuffer((root / f"{char}.png").read_bytes(), np.uint8), 0)
        tiles.append(cv2.resize(255 - raw, (height, height), interpolation=cv2.INTER_AREA))
    mask = np.hstack(tiles)
    mask.flags.writeable = False
    return mask


def _arabic_label(label: str) -> bool:
    word = label.rstrip("?")
    return bool(word) and all(c in ARABIC for c in word)


def _label_mask(label: str, height: int) -> np.ndarray:
    mask = arabic_word_mask(label.rstrip("?"), height)
    if label.endswith("?"):
        mark = np.zeros((height, height), np.uint8)
        cv2.putText(mark, "?", (2, height - 3), FONT, height / 30, 255, 1, cv2.LINE_AA)
        mask = np.hstack((mark, mask))
    return mask


def _paint_label(image: np.ndarray, mask: np.ndarray, x: int, y: int, color: Color) -> None:
    top = max(0, y - mask.shape[0])
    bottom = min(y, image.shape[0])
    right = min(image.shape[1], x + mask.shape[1])
    if bottom <= top or right <= x:
        return
    alpha = (
        mask[top - (y - mask.shape[0]) : bottom - (y - mask.shape[0]), : right - x, None].astype(
            np.float32
        )
        / 255
    )
    target = image[top:bottom, x:right]
    target[:] = (target * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def draw_status(image: np.ndarray, status: Status) -> int:
    """Draw in place on a uint8 BGR image and return the bar height in pixels."""
    height, width = image.shape[:2]
    scale = max(0.35, 0.6 * height / 720)
    thick = max(1, round(1.7 * scale))
    line = round(38 * scale)
    pad = round(14 * scale)
    items = entries(status)

    glyph_height = max(12, line)

    def measure(text: str) -> int:
        if _arabic_label(text):
            return _label_mask(text, glyph_height).shape[1]
        return cv2.getTextSize(text, FONT, scale, thick)[0][0]

    header = status.state + (f"   FPS {status.fps:.1f}" if status.fps is not None else "")
    if status.results is not None:
        count = [e.status for e in items].count
        header += f"   found {count('EXACT')}   uncertain {count('UNCERTAIN')}"
        header += f"   missing {count('NOT_FOUND')}"

    # Lay out first: the background must be darkened before any text is drawn.
    places = []
    x, row = pad, 1
    for item in items:
        label = item.word + ("?" if item.status == "UNCERTAIN" else "")
        size = line + measure(label)
        if x > pad and x + size > width - pad:
            x, row = pad, row + 1
        places.append((item, label, x, row))
        x += size + pad
    hint_row = row + 1 if items else 1
    first_debug = hint_row + bool(status.hint)
    bar = min(height, pad + line * (first_debug + len(status.debug)))
    image[:bar] = cv2.convertScaleAbs(image[:bar], alpha=0.3)

    def base(row: int) -> int:
        return pad // 2 + line * row + round(24 * scale)

    cv2.putText(image, header, (pad, base(0)), FONT, scale, TEXT, thick, cv2.LINE_AA)
    for item, label, x, row in places:
        y = base(row)
        middle = y - round(8 * scale)
        radius = round(9 * scale)
        if item.status in ("EXACT", "UNCERTAIN"):
            fill = cv2.FILLED if item.status == "EXACT" else thick
            cv2.circle(image, (x + radius, middle), radius, item.color, fill, cv2.LINE_AA)
        start = x + line * 2 // 3
        if _arabic_label(label):
            _paint_label(image, _label_mask(label, glyph_height), start, y, item.color)
        else:
            cv2.putText(image, label, (start, y), FONT, scale, item.color, thick, cv2.LINE_AA)
        if item.status == "NOT_FOUND":
            end = start + measure(label)
            cv2.line(image, (start, middle), (end, middle), item.color, thick, cv2.LINE_AA)
    if status.hint:
        place = pad, base(hint_row)
        cv2.putText(image, status.hint, place, FONT, scale, HINT, thick, cv2.LINE_AA)
    for i, text in enumerate(status.debug):
        y = base(first_debug + i)
        cv2.putText(image, text, (pad, y), FONT, scale * 0.8, PENDING, thick, cv2.LINE_AA)
    return bar
