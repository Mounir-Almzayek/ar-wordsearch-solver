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
from ar_wordsearch.pipeline import stages  # noqa: E402
from ar_wordsearch.recognition.orientation import Orientation  # noqa: E402
from ar_wordsearch.recognition.reader import Candidate, CellReading  # noqa: E402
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


def test_detector_requires_the_prepared_frame():
    detector = stages.GridDetector(stages.Settings(width=stages.DETECTION_WIDTH))
    with pytest.raises(ValueError):
        detector.detect(np.zeros((720, 1280), np.uint8))


def directions(*values):
    return [Orientation(i, None, count, mean, np.eye(3)) for i, (count, mean) in enumerate(values)]


def test_direction_follows_words_and_uses_confidence_only_for_clear_ties():
    choose = stages.choose_direction
    assert choose(directions((1, 0.2), (0, 0.9), (0, 0.1), (0, 0.1))).turns_ccw == 0
    assert choose(directions((0, 0.2), (0, 0.7), (0, 0.4), (0, 0.1))).turns_ccw == 1
    assert choose(directions((0, 0.5), (0, 0.6), (0, 0.1), (0, 0.1))) is None


def cell(*pairs, confidence=0.05):
    return CellReading(tuple(Candidate(c, s) for c, s in pairs), confidence)


def fuse(fusion, page, *cells):
    matrices = []
    for value in cells:
        matrix = np.full((8, 8), None, object)
        matrix[:] = cell(("A", 0.9), ("B", 0.4), ("C", 0.3), confidence=0.9)
        matrix[2, 3] = value
        matrices.append(matrix)
    result = fusion(page, matrices)
    return result.letters[2, 3], result.confidence[2, 3], result.evidence[2, 3]


def make_page(seed):
    p = stages.CELL_PX
    return np.random.default_rng(seed).integers(0, 256, (8 * p, 8 * p), np.uint8)


def test_fusion_settles_letters_that_flip_between_frames():
    o, q = cell(("O", 0.64), ("Q", 0.58), ("D", 0.5)), cell(("Q", 0.62), ("O", 0.58), ("G", 0.5))
    fusion, page = stages.LetterFusion(), make_page(1)
    letter, confidence, evidence = fuse(fusion, page, o, q, o)
    assert letter == "O" and confidence < stages.LOW_CONFIDENCE
    assert [c.char for c in evidence.candidates][:2] == ["O", "Q"]
    # Now Q leads by a little. The page did not change, so the letter must not either.
    assert fuse(fusion, page, q, q, o)[0] == "O"
    assert fuse(fusion, make_page(2), q, q, o)[0] == "Q"


def test_fusion_accepts_a_really_different_letter_and_rejects_unreadable_cells():
    fusion, page = stages.LetterFusion(), make_page(1)
    a, z = cell(("A", 0.9), ("R", 0.4)), cell(("Z", 0.9), ("A", 0.3))
    assert fuse(fusion, page, a, a, a)[0] == "A"
    assert fuse(fusion, page, z, z, z)[0] == "Z"
    letter, confidence, _ = fuse(fusion, page, CellReading(), CellReading(), a)
    assert letter == "" and confidence == 0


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
