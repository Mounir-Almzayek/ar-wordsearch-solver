from dataclasses import dataclass, field, replace
from enum import Enum
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ar_wordsearch.ar.projection import pose_from_corners
from ar_wordsearch.ar.renderer import ArRenderer
from ar_wordsearch.pipeline.controller import Controller, advice, fit_frame
from ar_wordsearch.video.source import FramePacket

P = 24
LETTERS = tuple("XXCATXXXXX" if row == 4 else "X" * 10 for row in range(8))
CORNERS = np.array([[300, 250], [900, 270], [880, 680], [280, 650]], np.float32)
BAR = 170


class State(Enum):
    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"


@dataclass
class Pose:
    valid: bool = True
    h_g2f: np.ndarray | None = field(default_factory=lambda: pose_from_corners(CORNERS, (8, 10), P))
    corners_f: np.ndarray | None = field(default_factory=lambda: CORNERS)
    inlier_count: int = 50
    reprojection_error_px: float | None = 0.4


@dataclass
class Mask:
    mask_g: np.ndarray = field(default_factory=lambda: np.zeros((8 * P, 10 * P), bool))
    valid: bool = True
    coverage: float = 0.0


@dataclass
class Result:
    """Same fields as the T4 SessionResult that the controller reads."""

    state: State = State.TRACK
    pose: Pose = field(default_factory=Pose)
    mask: Mask | None = field(default_factory=Mask)
    version: int | None = 1
    matrix_to_search: tuple | None = None
    search_evidence: np.ndarray | None = None
    overlay_allowed: bool = True
    detection_ran: bool = False
    stability: object | None = None
    clarity: object | None = None


class Session:
    def __init__(self, *results):
        self.results = list(results)
        self.frames = []
        self.resets = 0

    def step(self, gray, frame_id, *, timestamp=None):
        self.frames.append((gray.shape, frame_id))
        return self.results.pop(0)

    def reset(self):
        self.resets += 1


FOUND = Result(matrix_to_search=LETTERS)


def make(*results, **options):
    session = Session(*results)
    controller = Controller(
        lambda packet: cv2.cvtColor(packet.bgr, cv2.COLOR_BGR2GRAY),
        session,
        ("CAT", "DOG"),
        ArRenderer(),
        cell_px=P,
        **options,
    )
    return controller, session


def packet(index=0, size=(720, 1280)):
    image = np.random.default_rng(index).integers(0, 256, (*size, 3), np.uint8)
    return FramePacket(index, index / 30, image)


def test_search_runs_once_and_the_overlay_stays():
    controller, _ = make(FOUND, Result(), Result())
    steps = [controller.step(packet(i)) for i in range(3)]
    assert [s.metrics.overlay for s in steps] == ["drawn"] * 3
    assert [s.metrics.search_ms is not None for s in steps] == [True, False, False]
    assert controller.searches == 1 and controller.renderer.redraws == 1
    assert {r.word: r.status for r in controller.renderer.solution.results} == {
        "CAT": "EXACT",
        "DOG": "NOT_FOUND",
    }


@pytest.mark.parametrize(
    "later, reason",
    [
        (Result(pose=Pose(False, None, None, 0, None), mask=None), "invalid pose"),
        (Result(version=2), "stale solution"),
        (Result(version=None), "stale solution"),
        (Result(overlay_allowed=False), "unconfirmed page"),
        (Result(mask=None), "unknown occlusion"),
    ],
)
def test_overlay_disappears_when_tracking_objects(later, reason):
    controller, _ = make(FOUND, later)
    controller.step(packet())
    frame = packet(1)
    step = controller.step(frame)
    assert step.metrics.overlay == reason
    assert np.array_equal(step.image[BAR:], frame.bgr[BAR:])


def test_new_page_replaces_the_solution():
    other = tuple(row.replace("CAT", "DOG") for row in LETTERS)
    controller, _ = make(FOUND, Result(version=2, matrix_to_search=other))
    controller.step(packet())
    controller.step(packet(1))
    solution = controller.renderer.solution
    assert solution.token == 2 and [r.status for r in solution.results] == ["NOT_FOUND", "EXACT"]


def test_candidates_are_searched_only_when_supplied():
    @dataclass
    class Letter:
        char: str
        score: float

    @dataclass
    class Cell:
        candidates: tuple
        confidence: float = 0.9
        valid: bool = True

    evidence = np.empty((8, 10), object)
    for index in np.ndindex(evidence.shape):
        evidence[index] = Cell((Letter(LETTERS[index[0]][index[1]], 0.9),))
    evidence[4, 3] = Cell((Letter("O", 0.5), Letter("A", 0.49)), 0.05)
    letters = tuple(row.replace("CAT", "COT") for row in LETTERS)
    for given, status in ((evidence, "UNCERTAIN"), (None, "NOT_FOUND")):
        result = replace(FOUND, matrix_to_search=letters, search_evidence=given)
        controller, _ = make(result, low_confidence=0.3)
        controller.step(packet())
        assert controller.renderer.solution.results[0].status == status


def test_later_readings_replace_the_solution_only_when_it_gets_better():
    worse = tuple(row.replace("CAT", "CXT") for row in LETTERS)
    better = (*LETTERS[:-1], "XXXDOGXXXX")
    offers = [None, worse, better, better]
    controller, _ = make(FOUND, *[Result()] * 4, refine=lambda gray, result: offers.pop(0))
    words = []
    for i in range(5):
        step = controller.step(packet(i))
        assert step.metrics.overlay == "drawn"
        words.append([r.word for r in controller.renderer.solution.results if r.hits])
    assert words == [["CAT"], ["CAT"], ["CAT"], ["CAT", "DOG"], ["CAT", "DOG"]]
    assert len(offers) == 1  # everything is exact, so no further reading is needed


def test_doubted_or_replaced_pages_are_not_refined():
    asked = []
    controller, _ = make(
        FOUND,
        Result(version=2),
        Result(overlay_allowed=False),
        refine=lambda gray, result: asked.append(1),
    )
    for i in range(3):
        controller.step(packet(i))
    assert asked == []


def test_reset_clears_every_part():
    calls = []
    controller, session = make(FOUND, Result(), on_reset=lambda: calls.append(1))
    controller.step(packet())
    controller.reset()
    assert session.resets == 1 and calls == [1]
    assert controller.step(packet(1)).metrics.overlay == "no solution"


def test_debug_view_marks_covered_cells_without_touching_the_input():
    mask = Mask()
    mask.mask_g[:P, :P] = True
    controller, _ = make(FOUND, Result(mask=mask), Result(mask=mask))
    controller.step(packet())
    plain = controller.step(packet(1)).image
    controller.debug = True
    frame = packet(1)
    original = frame.bgr.copy()
    marked = controller.step(FramePacket(2, 1, frame.bgr)).image
    assert np.array_equal(frame.bgr, original)
    corner = tuple(CORNERS[0].astype(int))
    region = slice(corner[1] - 5, corner[1] + 40), slice(corner[0] - 5, corner[0] + 60)
    assert (plain[region] != marked[region]).any()


def test_debug_view_survives_a_lost_page():
    controller, _ = make(Result(pose=Pose(False, None, None, 0, None), mask=None, version=None))
    controller.debug = True
    assert controller.step(packet()).metrics.overlay == "no solution"


def test_advice_names_what_is_missing():
    def waiting(stable=True, corners=True, clear=True, size=40, state=State.READ):
        cells = np.full((8, 10), True)
        cells[0, 0] = clear
        return Result(
            state,
            stability=SimpleNamespace(stable=stable),
            clarity=SimpleNamespace(full_grid_visible=corners, plausible=cells, min_cell_px=size),
        )

    assert "black frame" in advice(Result(State.SEARCH))
    assert "corners" in advice(waiting(corners=False, stable=False))
    assert "still" in advice(waiting(stable=False))
    assert "unclear" in advice(waiting(clear=False))
    assert "Reading" in advice(waiting())
    assert "closer" in advice(waiting(size=17))
    assert "closer" in advice(waiting(size=17, state=State.TRACK))
    assert advice(waiting(state=State.TRACK)) == advice(Result(State.TRACK)) == ""


def test_large_images_shrink_to_720p_and_keep_their_shape():
    assert fit_frame(np.zeros((1754, 1240, 3), np.uint8)).shape == (720, 509, 3)
    assert fit_frame(np.zeros((1080, 1920, 3), np.uint8)).shape == (720, 1280, 3)
    small = np.zeros((480, 640, 3), np.uint8)
    assert fit_frame(small) is small
    controller, session = make(Result(version=None))
    controller.step(packet(0, (1440, 2560)))
    assert session.frames == [((720, 1280), 0)]
