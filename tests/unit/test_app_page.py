import cv2
import numpy as np

from ar_wordsearch.pipeline.page import (
    PAPER,
    centered_cells,
    flatten_light,
    sharpen_letters,
    turned_window,
    widened_frames,
)

P = 48


def letters(shape=(8, 8), move=lambda r, c: (0, 0)):
    """White page with one block per cell, at an optional offset from the cell center."""
    page = np.full((shape[0] * P, shape[1] * P), 240, np.uint8)
    for r in range(shape[0]):
        for c in range(shape[1]):
            dx, dy = move(r, c)
            x, y = c * P + P // 2 + dx, r * P + P // 2 + dy
            cv2.rectangle(page, (x - 7, y - 10), (x + 7, y + 10), 40, cv2.FILLED)
    return page


def test_normalized_light_separates_ink_with_one_threshold():
    page = letters((8, 16)).astype(float)
    ink = page < 100
    shaded = (page * np.linspace(1, 0.25, page.shape[0])[:, None]).astype(np.uint8)
    assert shaded[~ink].min() < shaded[ink].max() + 45  # one threshold is unsafe before
    flat = flatten_light(shaded)
    assert flat.dtype == np.uint8 and flat.shape == shaded.shape
    assert flat[ink].max() < 0.5 * PAPER < 0.8 * PAPER < np.percentile(flat[~ink], 1)


def test_black_and_tiny_images_do_not_fail():
    assert not flatten_light(np.zeros((720, 1280), np.uint8)).any()
    assert flatten_light(np.full((9, 7), 90, np.uint8)).shape == (9, 7)


def test_frames_are_enlarged_about_their_center():
    ink = np.zeros((400, 600), np.uint8)
    cv2.rectangle(ink, (200, 100), (400, 300), 255, 2)
    cv2.circle(ink, (80, 200), 60, 255, 2)  # not a quadrilateral
    cv2.rectangle(ink, (500, 20), (520, 40), 255, 2)  # too small
    x, y, w, h = cv2.boundingRect(widened_frames(ink, 0.1))
    assert abs(x + w / 2 - 300) <= 2 and abs(y + h / 2 - 200) <= 2
    assert 216 <= w <= 228 and 216 <= h <= 228
    assert not widened_frames(np.zeros_like(ink), 0.1).any()


def test_windows_follow_letters_on_a_wavy_page():
    def wave(r, c):
        return (3, round(9 * np.sin(c)))

    page = letters(move=wave)
    padded, windows = centered_cells(page, (8, 8), P)
    assert padded.shape == (9 * P, 9 * P) and len(windows) == 64
    for i, (x, y, right, bottom) in enumerate(windows):
        assert (right - x, bottom - y) == (P, P)
        ys, xs = np.nonzero(padded[y:bottom, x:right] < 100)
        assert abs(xs.mean() - P / 2) <= 1.5 and abs(ys.mean() - P / 2) <= 1.5, i


def test_letter_touching_the_grid_edge_gets_a_clear_margin():
    padded, windows = centered_cells(letters(move=lambda r, c: (-17, 0)), (8, 8), P)
    x, y, right, bottom = windows[0]
    cell = padded[y:bottom, x:right]
    assert (cell < 100).any() and cell[:, 0].min() == PAPER


def test_empty_or_doubtful_cells_keep_the_regular_window():
    page = letters()
    page[:P, :P] = 240  # empty
    page[:P, P : 2 * P] = 240
    cv2.rectangle(page, (P + 4, 8), (P + 12, 28), 40, cv2.FILLED)  # two marks
    cv2.rectangle(page, (P + 30, 8), (P + 38, 28), 40, cv2.FILLED)
    _, windows = centered_cells(page, (8, 8), P)
    assert windows[0] == (24, 24, 72, 72) and windows[1] == (72, 24, 120, 72)


def test_sharpening_reopens_a_gap_closed_by_blur():
    page = np.full((96, 96), 230, np.uint8)
    page[30:66, 36:44] = page[30:66, 52:60] = 40  # two strokes with a gap of 8 px
    soft = cv2.GaussianBlur(page, (0, 0), 5)
    before = int(soft[48, 48]) - int(soft[48, 40])
    result = sharpen_letters(soft, 96)
    after = int(result[48, 48]) - int(result[48, 40])
    assert after > 2 * before and result.shape == page.shape
    blank = np.full((96, 96), 230, np.uint8)
    assert np.abs(sharpen_letters(blank, 96).astype(int) - 230).max() <= 1


def test_turned_windows_show_the_same_pixels():
    image = np.random.default_rng(0).integers(0, 256, (90, 140), np.uint8)
    window = (20, 10, 70, 50)
    x, y, right, bottom = window
    for turns in range(4):
        a, b, c, d = turned_window(window, image.shape, turns)
        expected = np.rot90(image[y:bottom, x:right], turns)
        assert np.array_equal(np.rot90(image, turns)[b:d, a:c], expected)
