import numpy as np
import pytest

from ar_wordsearch.ar.canvas import PALETTE, CanvasConfig, cell_center, draw_overlay, word_colors
from ar_wordsearch.search.solver import WordHit, WordResult, solve

P = 24


def result(word, *paths, status="EXACT"):
    hits = tuple(WordHit(word, path, (0, 1), (), None, status) for path in paths)
    return WordResult(word, status if hits else "NOT_FOUND", hits)


def alpha_at(overlay, row, col):
    x, y = cell_center(row, col, overlay.cell_px)
    return int(overlay.bgra[round(y), round(x), 3])


def test_strokes_cover_exactly_the_solved_cells_in_a_nonsquare_grid():
    grid = ["XXXXXXXXXX"] * 8
    grid[1] = "XXCATXXXXX"
    grid[5] = "XXXXXXGODX"
    results = solve(grid, ["CAT", "DOG", "BIRD"])
    overlay = draw_overlay(results, (8, 10), P)
    assert overlay.bgra.shape == (8 * P, 10 * P, 4)
    inside = {(r, c) for r in range(8) for c in range(10) if alpha_at(overlay, r, c)}
    assert inside == {(1, 2), (1, 3), (1, 4), (5, 6), (5, 7), (5, 8)}


@pytest.mark.parametrize(
    "path", [((3, 2), (3, 3), (3, 4)), ((2, 2), (3, 3), (4, 4)), ((4, 3), (3, 3), (2, 3))]
)
def test_stroke_is_centered_with_round_ends(path):
    overlay = draw_overlay([result("CAT", path)], (8, 8), P)
    weight = overlay.bgra[..., 3].astype(float)
    y, x = np.nonzero(weight)
    w = weight[y, x]
    expected = np.mean([cell_center(r, c, P) for r, c in path], axis=0)
    assert np.allclose(((x * w).sum() / w.sum(), (y * w).sum() / w.sum()), expected, atol=0.3)
    # A square cap would reach 1.41 radii. Skip the faint antialiased fringe.
    x, y = x[w > w.max() / 2], y[w > w.max() / 2]
    ends = np.array([cell_center(*path[0], P), cell_center(*path[-1], P)])
    a, b = ends
    points = np.column_stack((x, y))
    t = np.clip((points - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    distance = np.linalg.norm(points - (a + t[:, None] * (b - a)), axis=1)
    radius = round(CanvasConfig().thickness * P) / 2
    assert radius - 1 < distance.max() < radius + 1.5


def test_letters_stay_visible_and_repeats_are_not_darker():
    path = ((2, 1), (2, 2), (2, 3))
    single = draw_overlay([result("CAT", path)], (8, 8), P)
    repeated = draw_overlay([result("CAT", path, path[::-1]), result("CAT", path)], (8, 8), P)
    solid = single.bgra[..., 3] == round(CanvasConfig().opacity * 255)
    assert solid.any() and np.array_equal(single.bgra[solid], repeated.bgra[solid])
    assert single.bgra[..., 3].max() == repeated.bgra[..., 3].max() < 128


def test_crossing_words_keep_both_colors():
    across = result("CAT", ((3, 2), (3, 3), (3, 4)))
    down = result("DAY", ((2, 3), (3, 3), (4, 3)))
    overlay = draw_overlay([across, down], (8, 8), P)
    assert alpha_at(overlay, 2, 3) < alpha_at(overlay, 3, 3) < 255
    for (row, col), color in (((3, 2), PALETTE[0]), ((2, 3), PALETTE[1])):
        x, y = cell_center(row, col, P)
        expected = np.array(color) * CanvasConfig().opacity
        assert np.allclose(overlay.bgra[round(y), round(x), :3], expected, atol=1)


def test_uncertain_word_is_hollow_and_missing_word_is_not_drawn():
    path = ((3, 2), (3, 3), (3, 4))
    exact = draw_overlay([result("CAT", path)], (8, 8), P)
    uncertain = draw_overlay([result("CAT", path, status="UNCERTAIN")], (8, 8), P)
    assert alpha_at(uncertain, 3, 3) < alpha_at(exact, 3, 3) / 2
    assert uncertain.bgra[..., 3].max() == exact.bgra[..., 3].max()
    assert not draw_overlay([result("CAT")], (8, 8), P).bgra.any()


def test_single_cell_and_bent_paths_are_drawn():
    bent = ((1, 1), (1, 2), (2, 2), (3, 3))
    overlay = draw_overlay([result("A", ((6, 6),)), result("BEND", bent)], (8, 8), P)
    inside = {(r, c) for r in range(8) for c in range(8) if alpha_at(overlay, r, c)}
    assert inside == {(6, 6), *bent}


def test_colors_are_distinct_stable_and_limited():
    colors = word_colors(["A", "B", "A", "C"])
    assert list(colors) == ["A", "B", "C"]
    assert len(set(PALETTE)) == len(PALETTE) == 10
    # A missing word keeps its place, so other words do not change color when it is found.
    assert word_colors(["A", "B", "C"])["C"] == colors["C"]
    with pytest.raises(ValueError):
        word_colors(map(str, range(11)))


@pytest.mark.parametrize("path", [((0, 0), (0, 8)), ((-1, 0), (0, 0)), ()])
def test_invalid_paths_are_rejected(path):
    with pytest.raises(ValueError):
        draw_overlay(
            [WordResult("CAT", "EXACT", (WordHit("CAT", path, (0, 1), (), None, "EXACT"),))],
            (8, 8),
            P,
        )


def test_invalid_configuration_status_and_shape_are_rejected():
    for values in ({"opacity": 1.2}, {"thickness": 0}, {"uncertain_fill": 0.9}):
        with pytest.raises(ValueError):
            CanvasConfig(**values)
    with pytest.raises(ValueError):
        draw_overlay([WordResult("CAT", "MAYBE", ())], (8, 8), P)
    with pytest.raises(ValueError):
        draw_overlay([], (0, 8), P)


def test_layer_is_read_only():
    with pytest.raises(ValueError):
        draw_overlay([], (8, 8), P).bgra[0, 0] = 1
