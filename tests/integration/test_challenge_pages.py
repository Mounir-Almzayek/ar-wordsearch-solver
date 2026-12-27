"""Pages that break the usual assumptions: colors, scripts, missing and nested frames."""

from concurrent.futures import Future
from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.alphabet import ARABIC, SCRIPT_OF
from ar_wordsearch.pipeline.lattice import find_lattice
from ar_wordsearch.pipeline.stages import build_controller
from ar_wordsearch.video.source import FramePacket

ASSETS = Path(__file__).resolve().parents[2] / "assets/templates"
FOLDERS = {"en": "DejaVuSans-Bold", "ar": "arabic/NotoNaskhArabic/full"}
FOLDERS |= {"digit": "digits/DejaVuSans-Bold", "arabic_digit": "digits_arabic/NotoNaskhArabic"}
CELL, LEFT, TOP = 44, 420, 130
ENGLISH = [
    "CAMERAQZ",
    "WPIXELKJ",
    "GHEDGEBU",
    "FVISIONT",
    "RKERNELY",
    "LMATRIXO",
    "BNUJWQZP",
    "SDFGHKTV",
]
MIXED = [
    "CAMERA7Z",
    "شمسPIXEL",
    "2026عEDG",
    "قمرVISIO",
    "K5بحرW3H",
    "صTنجم8QU",
    "BدJ4WطZP",
    "SDغG9KضV",
]


class Inline:
    def submit(self, task, *args):
        future = Future()
        future.set_result(task(*args))
        return future


def glyph(char):
    path = ASSETS / FOLDERS[SCRIPT_OF[char]] / f"{char}.png"
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(image, (CELL, CELL), interpolation=cv2.INTER_AREA)


def frame(rows, style="frame", white_on_dark=False):
    image = np.full((720, 1280), 255, np.uint8)
    n = len(rows)
    for r, row in enumerate(rows):
        for c, char in enumerate(row):
            y, x = TOP + r * CELL, LEFT + c * CELL
            image[y : y + CELL, x : x + CELL] = glyph(char)
    x0, y0, x1, y1 = LEFT - 6, TOP - 6, LEFT + n * CELL + 6, TOP + n * CELL + 6
    if style in ("frame", "nested"):
        cv2.rectangle(image, (x0, y0), (x1, y1), 0, 3)
    if style == "nested":
        cv2.rectangle(image, (x0 - 24, y0 - 24), (x1 + 24, y1 + 24), 0, 3)
    if style == "corners":
        for x, y, i, j in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x1, y1, -1, -1), (x0, y1, 1, -1)):
            cv2.line(image, (x, y), (x + 30 * i, y), 0, 4)
            cv2.line(image, (x, y), (x, y + 30 * j), 0, 4)
    image = cv2.GaussianBlur(image, (0, 0), 0.7)
    if white_on_dark:
        image = 255 - image
    return cv2.cvtColor(np.uint8(20 + image * 0.8), cv2.COLOR_GRAY2BGR)


def found_paths(rows, words, **options):
    controller = build_controller(words, Inline())
    image = frame(rows, **options)
    noise = np.random.default_rng(1)
    for i in range(40):
        view = np.clip(image + noise.normal(0, 2, image.shape), 0, 255).astype(np.uint8)
        step = controller.step(FramePacket(i, i / 30, view))
        if step.metrics.overlay == "drawn":
            break
    solution = controller.renderer.solution
    assert solution is not None
    return {
        r.word: {"".join(rows[a][b] for a, b in hit.path) for hit in r.hits}
        for r in solution.results
    }


@pytest.mark.parametrize(
    "options",
    [
        {"white_on_dark": True},
        {"style": "corners"},
        {"style": "none"},
        {"style": "corners", "white_on_dark": True},
        {"style": "nested"},
    ],
    ids=str,
)
def test_unusual_page_styles(options):
    words = ("CAMERA", "PIXEL", "EDGE", "VISION", "KERNEL", "MATRIX", "ROBOT")
    found = found_paths(ENGLISH, words, **options)
    assert all(found[word] == {word} for word in words[:-1])
    assert not found["ROBOT"]


def test_page_with_english_arabic_and_digits():
    words = ("CAMERA", "PIXEL", "شمس", "قمر", "بحر", "2026", "ROBOT", "ليل")
    found = found_paths(MIXED, words)
    assert all(word in found[word] for word in words[:-2])
    assert not found["ROBOT"] and not found["ليل"]


def test_foreign_glyphs_do_not_block_a_page_with_an_english_word_list():
    found = found_paths(MIXED, ("CAMERA", "PIXEL", "ROBOT", "KERNEL", "MATRIX"))
    assert "CAMERA" in found["CAMERA"] and "PIXEL" in found["PIXEL"]


def test_no_lattice_without_a_regular_grid():
    rng = np.random.default_rng(0)
    ink = np.zeros((540, 960), np.uint8)
    assert find_lattice(ink) is None
    for x, y in zip(rng.integers(0, 940, 300), rng.integers(20, 520, 300)):
        cv2.putText(ink, "A", (int(x), int(y)), 0, 0.5, 255, 2)
    assert find_lattice(ink) is None


def test_every_script_has_its_letters():
    assert SCRIPT_OF[ARABIC[0]] == "ar" and SCRIPT_OF["0"] == "digit"
