from dataclasses import dataclass

import numpy as np
import pytest

from ar_wordsearch.ar.projection import composite, pose_from_corners
from ar_wordsearch.ar.renderer import ArRenderer, Solution
from ar_wordsearch.search.solver import solve

P = 24
SHAPE = (8, 10)
WORDS = ("CAT", "DOG")
CORNERS = np.array([[300, 250], [900, 270], [880, 680], [280, 650]], float)
BAR = 120


@dataclass
class Mask:
    mask_g: np.ndarray
    valid: bool = True


def clear():
    return Mask(np.zeros((SHAPE[0] * P, SHAPE[1] * P), bool))


def solution(token=1, words=WORDS):
    grid = ["XXXXXXXXXX"] * 8
    grid[4] = "XXCATXXXXX"
    return Solution(token, SHAPE, P, solve(grid, words))


@pytest.fixture
def frame():
    return np.random.default_rng(5).integers(0, 256, (720, 1280, 3), np.uint8)


def show(renderer, frame, time=0.0, **changes):
    options = dict(
        h_g2f=pose_from_corners(CORNERS, SHAPE, P),
        token=1,
        occlusion=clear(),
        state="TRACK",
        fps=20.0,
        words=WORDS,
    )
    return renderer.render(frame, time, **{**options, **changes})


def test_current_solution_is_drawn_on_the_frame(frame):
    original = frame.copy()
    renderer = ArRenderer()
    renderer.set_solution(solution())
    shown = show(renderer, frame)
    assert shown.drawn and shown.image.shape == frame.shape
    assert (shown.image[BAR:] != frame[BAR:]).any()
    assert np.array_equal(frame, original)


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"token": 2}, "stale solution"),
        ({"token": None}, "stale solution"),
        ({"confirmed": False}, "unconfirmed page"),
        ({"h_g2f": None}, "invalid pose"),
        ({"h_g2f": np.zeros((3, 3))}, "invalid pose"),
        ({"occlusion": None}, "unknown occlusion"),
        ({"occlusion": Mask(clear().mask_g, valid=False)}, "unknown occlusion"),
    ],
)
def test_unsafe_overlay_is_hidden(frame, changes, reason):
    renderer = ArRenderer()
    renderer.set_solution(solution())
    shown = show(renderer, frame, **changes)
    assert not shown.drawn and shown.reason == reason
    assert np.array_equal(shown.image[BAR:], frame[BAR:])


def test_bar_keeps_words_of_a_doubted_page_but_not_of_another_one(frame):
    renderer = ArRenderer()
    renderer.set_solution(solution())
    drawn = show(renderer, frame).image[: BAR // 2]
    doubted = show(renderer, frame, confirmed=False).image[: BAR // 2]
    other = show(renderer, frame, token=2).image[: BAR // 2]
    assert np.array_equal(drawn, doubted) and not np.array_equal(drawn, other)


def test_nothing_is_drawn_before_solving_or_after_reset(frame):
    renderer = ArRenderer()
    assert show(renderer, frame).reason == "no solution"
    renderer.set_solution(solution())
    assert show(renderer, frame).drawn
    renderer.reset()
    assert show(renderer, frame).reason == "no solution"


def test_layer_is_redrawn_only_when_results_change(frame):
    renderer = ArRenderer()
    for i in range(5):
        renderer.set_solution(solution())
        assert show(renderer, frame, i / 30).drawn
    assert renderer.redraws == 1
    renderer.set_solution(solution(token=2))  # same letters confirmed again
    assert renderer.redraws == 1 and show(renderer, frame, 1, token=2).drawn
    renderer.set_solution(solution(words=("CAT", "XXX")))
    assert renderer.redraws == 2


def test_mirror_flips_video_and_overlay_but_not_the_bar(frame):
    plain, mirrored = ArRenderer(), ArRenderer(mirror=True)
    for renderer in (plain, mirrored):
        renderer.set_solution(solution())
    a, b = show(plain, frame).image, show(mirrored, frame).image
    assert np.array_equal(a[BAR:], b[BAR:, ::-1])
    dark = np.zeros_like(frame)
    a, b = show(plain, dark, 1).image, show(mirrored, dark, 1).image
    assert np.array_equal(a[: BAR // 2], b[: BAR // 2])


def test_occluded_cells_stay_clear_through_the_renderer(frame):
    renderer = ArRenderer()
    renderer.set_solution(solution())
    hand = clear()
    hand.mask_g[:, 3 * P :] = True
    shown = show(renderer, frame, occlusion=hand)
    expected = composite(frame, renderer._overlay, shown.h_g2f, hand.mask_g)
    assert shown.drawn and np.array_equal(shown.image[BAR:], expected[BAR:])


def test_lost_pose_does_not_smooth_into_the_next_one(frame):
    renderer = ArRenderer()
    renderer.set_solution(solution())
    show(renderer, frame, 0.0)
    show(renderer, frame, 0.03, h_g2f=None)
    moved = pose_from_corners(CORNERS + 40, SHAPE, P)
    shown = show(renderer, frame, 0.06, h_g2f=moved)
    assert np.allclose(shown.h_g2f, moved, atol=1e-3)
