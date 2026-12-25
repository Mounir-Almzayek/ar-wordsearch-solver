import numpy as np
import pytest

from ar_wordsearch.ar.canvas import PALETTE
from ar_wordsearch.ar.hud import HINT, MISSING, PENDING, Status, draw_status, entries
from ar_wordsearch.search.solver import WordHit, WordResult

WORDS = ("CAT", "DOG", "BIRD")


def results():
    path = ((0, 0), (0, 1), (0, 2))
    return (
        WordResult("CAT", "EXACT", (WordHit("CAT", path, (0, 1), (), None, "EXACT"),)),
        WordResult("DOG", "UNCERTAIN", (WordHit("DOG", path, (0, 1), (1,), 0.4, "UNCERTAIN"),)),
        WordResult("BIRD", "NOT_FOUND", ()),
    )


def has_color(image, color):
    """Compare hue only: antialiasing dims the one-pixel strokes of OpenCV 4 fonts."""
    pixels = image[image.max(axis=2) >= 100].astype(float)
    ratios = pixels / pixels.max(axis=1, keepdims=True)
    return (np.abs(ratios - np.array(color) / max(color)).max(axis=1) <= 0.04).any()


def test_words_use_their_line_color_and_missing_words_a_different_one():
    items = entries(Status("TRACK", 20, WORDS, results()))
    assert [(e.word, e.status) for e in items] == [
        ("CAT", "EXACT"),
        ("DOG", "UNCERTAIN"),
        ("BIRD", "NOT_FOUND"),
    ]
    assert [e.color for e in items] == [PALETTE[0], PALETTE[1], MISSING]
    assert MISSING not in PALETTE and PENDING not in PALETTE
    image = np.zeros((720, 1280, 3), np.uint8)
    draw_status(image, Status("TRACK", 20, WORDS, results()))
    assert has_color(image, PALETTE[0]) and has_color(image, PALETTE[1])
    assert not has_color(image, PALETTE[2])
    assert (image == MISSING).all(axis=2).any()


def test_unsolved_puzzle_is_pending_and_not_missing():
    assert {e.status for e in entries(Status("READ", None, WORDS))} == {"PENDING"}


def test_mismatched_results_are_rejected():
    for words in (WORDS[:2], WORDS[::-1]):
        with pytest.raises(ValueError):
            entries(Status("TRACK", 20, words, results()))


def test_text_changes_with_state_and_fps():
    def bar(state, fps):
        image = np.zeros((720, 1280, 3), np.uint8)
        draw_status(image, Status(state, fps))
        return image

    base = bar("TRACK", 20)
    assert (bar("LOST", 20) != base).any() and (bar("TRACK", 31) != base).any()


def test_hint_gets_its_own_line():
    plain, hinted = (np.zeros((720, 1280, 3), np.uint8) for _ in range(2))
    low = draw_status(plain, Status("LOCK", 20, WORDS))
    high = draw_status(hinted, Status("LOCK", 20, WORDS, hint="Hold the page still"))
    assert high > low and has_color(hinted, HINT) and not has_color(plain, HINT)


@pytest.mark.parametrize("size", [(720, 1280), (480, 640), (1280, 720), (60, 80)])
def test_long_lists_wrap_and_only_the_bar_changes(size):
    words = tuple(f"{chr(65 + i)}ABCDEFGHIJKLMNO" for i in range(10))
    image = np.full((*size, 3), 200, np.uint8)
    height = draw_status(image, Status("TRACK", 20, words, debug=("pose ok",)))
    assert 0 < height <= size[0]
    assert (image[height:] == 200).all()
    if size == (720, 1280):
        one_row = draw_status(image, Status("TRACK", 20, WORDS))
        assert one_row < height < 0.35 * size[0]
        assert (image[:height, -4:] <= 200).all()
