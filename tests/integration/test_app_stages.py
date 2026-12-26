"""Application stages with the real T1–T4 code. Skipped until those branches are merged."""

import json
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest

for module in ("recognition.reader", "pipeline.t4_session"):
    pytest.importorskip(f"ar_wordsearch.{module}", reason="needs the T3 and T4 branches")
if not Path("scripts/t2/t2_pipeline.py").is_file():
    pytest.skip("needs the T2 branch", allow_module_level=True)

from ar_wordsearch import cli  # noqa: E402
from ar_wordsearch.ar.canvas import cell_center  # noqa: E402
from ar_wordsearch.pipeline import fast_reader, stages  # noqa: E402
from ar_wordsearch.recognition.orientation import Orientation  # noqa: E402
from ar_wordsearch.recognition.reader import Candidate, CellReading, Reader  # noqa: E402
from ar_wordsearch.search.solver import load_words, solve  # noqa: E402
from ar_wordsearch.video.source import FramePacket  # noqa: E402

CASES = json.loads(Path("tests/fixtures/t3_annotations.json").read_text(encoding="utf-8"))
WORDS = load_words("data/examples/words.txt")


class Inline:
    """Runs every job at once, so that results do not depend on timing."""

    def submit(self, function, *args):
        future = Future()
        future.set_result(function(*args))
        return future


def photograph(case, turns=0):
    """Supplied image, turned and centered on a 720p frame, with its true grid corners."""
    image = cv2.imread(f"data/examples/{case['image']}")
    h, w = image.shape[:2]
    scale = 640 / max(h, w)
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    corners = np.array(case["corners"], float) * scale
    for _ in range(turns):  # counterclockwise
        corners = np.column_stack((corners[:, 1], small.shape[1] - 1 - corners[:, 0]))
        small = np.rot90(small)
    h, w = small.shape[:2]
    frame = np.full((720, 1280, 3), 170, np.uint8)
    y, x = (720 - h) // 2, (1280 - w) // 2
    frame[y : y + h, x : x + w] = small
    return frame, corners + (x, y)


@pytest.mark.parametrize("case, turns", [(CASES[0], 0), (CASES[1], 3)])
def test_words_are_drawn_on_their_letters(case, turns):
    frame, corners = photograph(case, turns)
    controller = stages.build_controller(WORDS, Inline())
    for i in range(20):
        step = controller.step(FramePacket(i, i / 30, frame))
        if step.metrics.overlay == "drawn":
            break
    assert step.metrics.overlay == "drawn" and controller.searches == 1
    truth = {r.word: r for r in solve(case["labels"], WORDS)}
    n = len(case["labels"])
    to_frame = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [n, 0], [n, n], [0, n]]), corners.astype(np.float32)
    )
    solution = controller.renderer.solution
    for result in solution.results:
        assert bool(result.hits) == bool(truth[result.word].hits)
        expected = [
            cv2.perspectiveTransform(np.array([[(c + 0.5, r + 0.5) for r, c in h.path]]), to_frame)
            for h in truth[result.word].hits
        ]
        for hit in result.hits:
            cells = np.array([[cell_center(r, c, solution.cell_px) for r, c in hit.path]])
            drawn = cv2.perspectiveTransform(cells, step.h_g2f)
            assert min(np.abs(drawn - e).max() for e in expected) < 5


def test_page_without_any_listed_word_is_reported_as_missing():
    frame, _ = photograph(CASES[0])
    words = ("ZEBRA", "QUARTZ", "WALRUS", "JIGSAW", "OXYGEN")
    controller = stages.build_controller(words, Inline())
    for i in range(20):
        controller.step(FramePacket(i, i / 30, frame))
    assert {r.status for r in controller.renderer.solution.results} == {"NOT_FOUND"}


def test_blank_and_foreign_frames_never_get_an_overlay():
    controller = stages.build_controller(WORDS, Inline())
    noise = np.random.default_rng(0).integers(0, 256, (720, 1280, 3), np.uint8)
    text = np.full((720, 1280, 3), 245, np.uint8)
    for row in range(12):
        line = "AN ORDINARY PAGE OF TEXT WITHOUT A FRAME"
        cv2.putText(text, line, (60, 60 + 52 * row), 0, 1, (20, 20, 20), 2)
    for i, frame in enumerate([np.zeros_like(noise)] * 4 + [noise] * 4 + [text] * 4):
        step = controller.step(FramePacket(i, i / 30, frame))
        assert step.metrics.overlay == "no solution" and step.metrics.state == "SEARCH"


@pytest.mark.parametrize("one_thread", [True, False])
def test_fast_reader_gives_the_same_readings_as_t3(one_thread, monkeypatch):
    monkeypatch.setattr(fast_reader, "ONE_THREAD", one_thread)
    frame, _ = photograph(CASES[1])
    detector = stages.GridDetector()
    gray = detector.prepare(FramePacket(0, 0, frame))
    found = detector.detect(gray)
    size = found.shape[1] * stages.CELL_PX, found.shape[0] * stages.CELL_PX
    grid = cv2.warpPerspective(gray, np.linalg.inv(found.h_g2f), size)
    letters = stages.LetterReader(WORDS)
    grid = cv2.resize(grid, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    # A wrong direction has many unclear letters, which use the shifted comparison.
    for image in (grid, np.rot90(grid)):
        page, windows = stages.centered_cells(image, found.shape, 2 * stages.CELL_PX)
        cells = letters._cells(windows, found.shape)
        fast, slow = letters.reader.read(page, cells), Reader().read(page, cells)
        for a, b in zip(fast.flat, slow.flat):
            assert [c.char for c in a.candidates] == [c.char for c in b.candidates]
            assert np.allclose(
                [c.score for c in a.candidates], [c.score for c in b.candidates], atol=1e-4
            )
            assert abs(a.confidence - b.confidence) < 1e-2


def test_detector_requires_the_prepared_frame():
    detector = stages.GridDetector()
    with pytest.raises(ValueError):
        detector.detect(np.zeros((720, 1280), np.uint8))


def against_a_window():
    """The page is much darker than the light behind it."""
    frame, _ = photograph(CASES[0])
    page = (frame != 170).any(axis=2)
    dark = np.full_like(frame, 130)
    dark[:430, 760:1230] = 250
    dark[page] = (frame[page] * 0.42).astype(np.uint8)
    return dark


def attempts(detector, frame, count):
    """Repeated searches in one picture, as the tracking session does it."""
    shapes = []
    for i in range(count):
        found = detector.detect(detector.prepare(FramePacket(i, i / 30, frame)))
        shapes.append(None if found is None else found.shape)
    return shapes


def test_search_finds_a_page_against_the_light():
    frame = against_a_window()
    assert attempts(stages.GridDetector("otsu"), frame, 1) == [None]
    assert (10, 10) in attempts(stages.GridDetector(), frame, 3)


def test_tracked_pages_never_use_the_adaptive_threshold():
    detector = stages.GridDetector(pose=lambda: np.eye(3))
    assert attempts(detector, against_a_window(), 3) == [None] * 3


@pytest.mark.parametrize("bend", [-1.0, 0.7, 1.2])
def test_strongly_bent_sheet_is_found_and_read(bend):
    frame, corners = photograph(CASES[0])
    frame = bent(frame, corners, bend)
    assert set(attempts(stages.GridDetector("otsu"), frame, 1)) <= {None, (10, 10)}
    controller = stages.build_controller(WORDS, Inline())
    for i in range(20):
        step = controller.step(FramePacket(i, i / 30, frame))
    assert step.metrics.overlay == "drawn" and step.sheet is not None
    found = {r.word: bool(r.hits) for r in controller.renderer.solution.results}
    assert found == {r.word: bool(r.hits) for r in solve(CASES[0]["labels"], WORDS)}


def test_page_held_by_a_shaking_hand_is_solved():
    frame, _ = photograph(CASES[0])
    controller = stages.build_controller(WORDS, Inline())
    for i in range(30):
        shift = np.float32([[1, 0, 4 * (-1) ** i], [0, 1, 0]])  # 8 px between frames
        moved = cv2.warpAffine(frame, shift, (1280, 720), borderValue=(170,) * 3)
        step = controller.step(FramePacket(i, i / 30, moved))
        if step.metrics.overlay == "drawn":
            break
    assert step.metrics.overlay == "drawn"


def directions(*values):
    return [Orientation(i, None, count, mean, np.eye(3)) for i, (count, mean) in enumerate(values)]


def test_direction_follows_words_and_uses_confidence_only_for_clear_ties():
    choose = stages.choose_direction
    assert choose(directions((1, 0.2), (0, 0.9), (0, 0.1), (0, 0.1))).turns_ccw == 0
    assert choose(directions((0, 0.2), (0, 0.7), (0, 0.4), (0, 0.1))).turns_ccw == 1
    assert choose(directions((0, 0.5), (0, 0.6), (0, 0.1), (0, 0.1))) is None


def cell(*pairs, confidence=0.05):
    return CellReading(tuple(Candidate(c, s) for c, s in pairs), confidence)


def fuse(fusion, *cells, others="A"):
    """Fuse 8x8 readings that differ in one cell, and return that cell."""
    matrices = []
    for value in cells:
        matrix = np.full((8, 8), None, object)
        matrix[:] = cell((others, 0.9), ("J", 0.4), ("K", 0.3), confidence=0.9)
        matrix[2, 3] = value
        matrices.append(matrix)
    result = fusion(matrices)
    return result.letters[2, 3], result.confidence[2, 3], result.evidence[2, 3]


def test_fusion_settles_letters_that_flip_between_frames():
    o, q = cell(("O", 0.64), ("Q", 0.58), ("D", 0.5)), cell(("Q", 0.62), ("O", 0.58), ("G", 0.5))
    fusion = stages.LetterFusion()
    letter, confidence, evidence = fuse(fusion, o, q, o)
    assert letter == "O" and confidence < stages.LOW_CONFIDENCE
    assert [c.char for c in evidence.candidates][:2] == ["O", "Q"]
    # Now Q leads by a little. The page did not change, so the letter must not either.
    assert fuse(fusion, q, q, o)[0] == "O"
    assert fuse(fusion, q, q, o, others="B")[0] == "Q"  # another page


def test_fusion_accepts_a_really_different_letter():
    fusion = stages.LetterFusion()
    a, z = cell(("A", 0.9), ("R", 0.4)), cell(("Z", 0.9), ("A", 0.3))
    assert fuse(fusion, a, a, a)[0] == "A"
    assert fuse(fusion, z, z, z)[0] == "Z"
    # A cell that was readable before keeps its letter while something hides it.
    assert fuse(fusion, CellReading(), CellReading(), a)[0] == "Z"


def test_unreadable_cell_stays_unknown_and_is_never_searched():
    fusion = stages.LetterFusion()
    letter, confidence, evidence = fuse(fusion, *[CellReading()] * 3)
    assert letter == "" and confidence == 0
    assert not evidence.valid and evidence.char is None
    matrix = np.full((8, 8), None, object)
    matrix[:] = cell(("B", 0.9), confidence=0.9)
    matrix[:4] = CellReading()  # half of the page is too much
    assert (fusion([matrix] * 3).letters[:4] == "").all()


def bent(frame, corners, cells):
    """Bend the sheet: the middle columns move down by up to this many cells."""
    size = float(np.linalg.norm(corners[1] - corners[0]))
    y, x = np.mgrid[: frame.shape[0], : frame.shape[1]].astype(np.float32)
    across = np.clip((x - corners[0, 0]) / size, 0, 1)
    down = np.clip((y - corners[0, 1]) / size, 0, 1)
    shift = 0.1 * size * cells * np.sin(np.pi * across) * (1.1 - 0.6 * down)
    return cv2.remap(
        frame, x, (y - shift).astype(np.float32), cv2.INTER_LINEAR, None, cv2.BORDER_REPLICATE
    )


def test_solution_stays_while_the_sheet_bends():
    frame, corners = photograph(CASES[0])
    controller = stages.build_controller(WORDS, Inline())
    shown = []
    for i in range(110):
        bend = 0.0 if i < 20 else 0.4 * np.sin((i - 20) / 25)
        step = controller.step(FramePacket(i, i / 30, bent(frame, corners, bend)))
        shown.append(step.metrics.overlay == "drawn")
    assert np.mean(shown[20:]) > 0.9 and controller.session.track <= 3


def another_puzzle(frame, corners, n):
    """The same sheet with other letters."""
    p = int(np.linalg.norm(corners[1] - corners[0]) / n)
    x0, y0 = corners[0].round().astype(int)
    other = frame.copy()
    other[y0 + 4 : y0 + n * p - 4, x0 + 4 : x0 + n * p - 4] = 250
    for r in range(n):
        for c in range(n):
            place = x0 + c * p + p // 4, y0 + r * p + 3 * p // 4
            letter = "BDFHJ"[(3 * r + 7 * c) % 5]
            cv2.putText(other, letter, place, cv2.FONT_HERSHEY_DUPLEX, p / 45, (15, 15, 15), 2)
    return other


def held(frame, corners, depth=0.5):
    """Two thumbs as bright as the paper cover the frame and this many cells next to it."""
    result = frame.copy()
    size = float(corners[1, 0] - corners[0, 0])
    y = round(float(corners[0, 1]) + 0.55 * size)
    for side, away in ((corners[0, 0], -1), (corners[1, 0], 1)):
        tip = round(float(side) - away * depth * size / 10), y
        end = round(float(side) + away * 0.4 * size), y + round(0.1 * size)
        cv2.line(result, tip, end, (170, 200, 235), round(size / 9), cv2.LINE_AA)
    return result


def show(controller, frames, start=0):
    """Run some frames and return whether each one had an overlay."""
    drawn = []
    for i, frame in enumerate(frames, start):
        step = controller.step(FramePacket(i, i / 30, frame))
        drawn.append(step.metrics.overlay == "drawn")
    return drawn


def test_replaced_page_of_the_same_size_never_shows_the_old_words():
    frame, corners = photograph(CASES[0])
    other = another_puzzle(frame, corners, len(CASES[0]["labels"]))
    controller = stages.build_controller(WORDS, Inline())
    assert show(controller, [frame] * 30)[-1]
    for i in range(30, 100):
        if show(controller, [other], i)[0]:
            assert not any(r.hits for r in controller.renderer.solution.results)


@pytest.mark.parametrize("bend", [0.0, 0.6])
def test_lost_page_comes_back_while_thumbs_hold_it(bend):
    frame, corners = photograph(CASES[0])
    controller = stages.build_controller(WORDS, Inline())
    assert show(controller, [bent(frame, corners, bend)] * 30)[-1]
    assert not any(show(controller, [np.full_like(frame, 120)] * 20, 30)[3:])
    drawn = show(controller, [held(bent(frame, corners, bend), corners)] * 60, 50)
    assert all(drawn[-20:]) and controller.session.recognized >= 1
    found = {r.word: bool(r.hits) for r in controller.renderer.solution.results}
    assert found == {r.word: bool(r.hits) for r in solve(CASES[0]["labels"], WORDS)}


def test_thumbs_never_confirm_another_puzzle():
    frame, corners = photograph(CASES[0])
    other = held(another_puzzle(frame, corners, len(CASES[0]["labels"])), corners)
    controller = stages.build_controller(WORDS, Inline())
    assert show(controller, [frame] * 30)[-1]
    show(controller, [np.full_like(frame, 120)] * 20, 30)
    for i in range(50, 130):
        if show(controller, [other], i)[0]:
            assert not any(r.hits for r in controller.renderer.solution.results)
    assert controller.session.recognized == 0


def test_reset_works_while_a_reading_is_running():
    frame, _ = photograph(CASES[0])
    with ThreadPoolExecutor(1) as executor:
        controller = stages.build_controller(WORDS, executor)
        for i in range(8):
            controller.step(FramePacket(i, i / 30, frame))
        controller.reset()
        assert controller.step(FramePacket(8, 1, frame)).metrics.overlay == "no solution"


def test_command_line_processes_an_image_folder(tmp_path):
    cli.main(
        ["--source", "data/examples", "--headless", "--limit", "12", "--output", str(tmp_path)]
    )
    (path,) = tmp_path.iterdir()
    assert len(path.read_text().splitlines()) == 13


def test_reflected_camera_input_recovers_words_and_geometry():
    frame, corners = photograph(CASES[0])
    mirrored = cv2.flip(frame, 1)
    source = type("Source", (), {"files": None, "camera": True})()
    source.read = iter([FramePacket(i, i / 30, mirrored) for i in range(20)] + [None]).__next__
    controller = stages.build_controller(WORDS, Inline())
    for packet in cli.packets(source, hold_s=1, input_mirrored=True):
        step = controller.step(packet)
        if step.metrics.overlay == "drawn":
            break
    assert step.metrics.overlay == "drawn"
    truth = {r.word: r for r in solve(CASES[0]["labels"], WORDS)}
    n = len(CASES[0]["labels"])
    transform = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [n, 0], [n, n], [0, n]]), corners.astype(np.float32)
    )
    solution = controller.renderer.solution
    for result in solution.results:
        assert bool(result.hits) == bool(truth[result.word].hits)
        expected = [
            cv2.perspectiveTransform(
                np.array([[(c + 0.5, r + 0.5) for r, c in hit.path]]), transform
            )
            for hit in truth[result.word].hits
        ]
        for hit in result.hits:
            cells = np.array([[cell_center(r, c, solution.cell_px) for r, c in hit.path]])
            drawn = cv2.perspectiveTransform(cells, step.h_g2f)
            assert min(np.abs(drawn - path).max() for path in expected) < 5
