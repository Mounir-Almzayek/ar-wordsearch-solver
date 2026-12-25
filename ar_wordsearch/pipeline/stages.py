"""Builds the application from the T1–T4 modules. Only this file knows their concrete types."""

import importlib
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.ar.renderer import ArRenderer
from ar_wordsearch.recognition.orientation import Orientation, rank_orientations
from ar_wordsearch.recognition.reader import Candidate, CellReading
from ar_wordsearch.search.solver import solve
from ar_wordsearch.tracking.config import SessionConfig, StabilityConfig
from ar_wordsearch.tracking.identity import IdentityConfig
from ar_wordsearch.video.preprocess import Settings, ink_mask
from ar_wordsearch.video.source import FramePacket

from .background import BackgroundReader, DeliveryConfig
from .controller import Controller
from .fast_reader import FastReader
from .page import (
    centered_cells,
    flatten_light,
    sharpen_letters,
    turned_window,
    widened_frames,
)
from .state import TrackingState
from .steady_session import SteadySession
from .t4_adapters import adapt_cell_readings, adapt_grid_geometry
from .t4_session import Detection, Reading, SessionResult
from .voting import VotingConfig

CELL_PX = 48
FIRST_READINGS = 5  # found 83% of the words on webcam photos, 3 readings found 77%
READER_SCALE = 2  # enlarging cells for the reader removes most unstable letters
DETECTION_WIDTH = 960
# Cells below this confidence may use their other candidates. Measured on webcam photos: 0.4
# finds more words than the 0.3 of the T3 report, while 0.5 starts to invent absent words.
LOW_CONFIDENCE = 0.40
READER_FLOOR = 0.001  # T4 laboratory value, not calibrated on camera video
# The T4 default of 1.2 px per frame never accepts a page held by hand. The limit counts per
# frame, so a slow computer needs more: at 12 frames per second a moving hand reached 17 px.
# T4 still rejects unsharp frames, and at least five readings are averaged.
STABILITY = StabilityConfig(enter_motion_px=16.0, exit_motion_px=24.0)
SAME_LETTERS = 0.7  # share of equal letters; different puzzles share about one in 26
KEEP_MARGIN = 0.05  # mean score by which another letter must win to replace a chosen one
MAX_UNREADABLE = 0.05  # share of cells that may stay unknown without blocking the puzzle
TIE_MARGIN = 1.3  # confidence ratio; the right direction reached 1.7 on both examples
_T2_FOLDER = Path(__file__).resolve().parents[2] / "scripts" / "t2"


def _load_t2() -> Callable:
    """T2 is still a folder of scripts that import each other by bare name."""
    if not (_T2_FOLDER / "t2_pipeline.py").is_file():
        raise ModuleNotFoundError(f"T2 detector not found in {_T2_FOLDER}", name="t2_pipeline")
    if str(_T2_FOLDER) not in sys.path:
        sys.path.append(str(_T2_FOLDER))
    return importlib.import_module("t2_pipeline").detect


class GridDetector:
    """Prepares every frame, and runs T2 on a T1 ink mask when tracking asks for it.

    Every stage receives the image with normalized light, because T2 counts rows and columns
    with a single threshold and loses the darker part of a page. The frame itself is searched
    in the original image.

    With "auto", a failed search continues with the next method on the next call. Otsu fails
    when the page and the room differ in brightness. The adaptive method finds such pages, but
    near a hand it can return wrong corners, so a tracked page only uses Otsu. The last method
    enlarges the frame for puzzles whose outer letters almost touch it.
    """

    def __init__(
        self, threshold: str = "auto", searching: Callable[[], bool] = lambda: True
    ) -> None:
        single = ((threshold, 0.0), (threshold, 0.03))
        auto = (("otsu", 0.0), ("adaptive", 0.0), ("adaptive", 0.03))
        self._methods = auto if threshold == "auto" else single
        self._method = 0
        self._searching = searching
        self._detect = _load_t2()
        self._raw: np.ndarray | None = None
        self._gray: np.ndarray | None = None

    def prepare(self, packet: FramePacket) -> np.ndarray:
        """Grayscale image with normalized light. Smaller images are made only for detection."""
        self._raw = cv2.cvtColor(packet.bgr, cv2.COLOR_BGR2GRAY)
        self._gray = flatten_light(self._raw)
        return self._gray

    def detect(self, gray: np.ndarray) -> Detection | None:
        """Detect on a small copy of the frame last given to prepare."""
        if self._raw is None or self._gray is not gray:
            raise ValueError("Expected the frame that was just prepared")
        searching = self._searching()
        method, grow = self._methods[self._method if searching else 0]
        height, width = gray.shape
        scale = min(1.0, DETECTION_WIDTH / width)
        size = round(width * scale), max(1, round(height * scale))
        raw, small = (
            image if scale == 1 else cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            for image in (self._raw, gray)
        )
        binary = ink_mask(raw, Settings(threshold=method))
        if grow:
            binary = widened_frames(binary, grow)
        hit = self._detect(small, binary, cell_size=CELL_PX)
        if hit is None or not all(8 <= n <= 16 for n in (hit.grid.rows, hit.grid.cols)):
            if searching:
                self._method = (self._method + 1) % len(self._methods)
            return None
        grid = hit.grid
        shape = grid.rows, grid.cols
        return adapt_grid_geometry(grid.H_g2f, shape, grid.cell_px, small.shape, gray.shape)


@dataclass(frozen=True)
class Region:
    """Cell bounds expected by the T3 reader: x, y, right, bottom."""

    row: int
    col: int
    bounds_g: tuple[int, int, int, int]


def grid_shape(grid: np.ndarray) -> tuple[int, int]:
    return grid.shape[0] // CELL_PX, grid.shape[1] // CELL_PX


def letters_of(cells: np.ndarray) -> np.ndarray:
    return np.array([[cell.char or "" for cell in row] for row in cells], "<U1")


def same_letters(first: np.ndarray, second: np.ndarray) -> bool:
    """Whether two readings show the same page. Bent sheets kept over 85% of their letters."""
    if first.shape != second.shape:
        return False
    return float((letters_of(first) == letters_of(second)).mean()) >= SAME_LETTERS


def choose_direction(ranked: Sequence[Orientation]) -> Orientation | None:
    """Take the direction with the most words. Confidence only breaks a tie, if it is clear.

    Without a tie-break, a page that contains none of the words would never be reported.
    """
    best = max(ranked, key=lambda r: (r.word_count, r.mean_confidence))
    ties = [r for r in ranked if r is not best and r.word_count == best.word_count]
    if any(best.mean_confidence < TIE_MARGIN * r.mean_confidence for r in ties):
        return None
    return best


class LetterReader:
    """T3 letters in tracker axes, in the text direction that contains the most words."""

    def __init__(self, words: Sequence[str]) -> None:
        self.words = tuple(dict.fromkeys(words))
        self.reader = FastReader()
        self.reset()

    def reset(self) -> None:
        self._track: int | None = None
        self._turns = 0

    def _count_exact(self, readings: np.ndarray) -> int:
        return sum(result.status == "EXACT" for result in solve(readings, self.words))

    def read(self, grid: np.ndarray, track: int) -> np.ndarray | None:
        """Matrix of T3 cell readings, or None when the text direction is unclear.

        The direction is chosen once for each uninterrupted track of a page.
        """
        shape = grid_shape(grid)
        cell_px = CELL_PX * READER_SCALE
        size = shape[1] * cell_px, shape[0] * cell_px
        large = cv2.resize(grid, size, interpolation=cv2.INTER_CUBIC)
        padded, windows = centered_cells(large, shape, cell_px)
        padded = sharpen_letters(padded, cell_px)
        if track != self._track:
            best = choose_direction(
                rank_orientations(
                    self.reader, padded, self._cells(windows, shape), self._count_exact
                )
            )
            if best is None:
                return None
            self._track, self._turns = track, best.turns_ccw
            # Search covers all directions, so letters return to tracker axes.
            return np.rot90(best.readings, -best.turns_ccw)
        turns = self._turns
        # The image is turned upright, while every window keeps its row and column in the tracker.
        upright = [turned_window(window, padded.shape, turns) for window in windows]
        return self.reader.read(np.rot90(padded, turns), self._cells(upright, shape))

    @staticmethod
    def _cells(windows: Sequence[tuple], shape: tuple[int, int]) -> list[Region]:
        return [Region(i // shape[1], i % shape[1], w) for i, w in enumerate(windows)]


class LetterFusion:
    """Soft voting over several readings of one page.

    Similar letters such as O and Q flip between frames, and on a 16x16 page some cell
    almost always disagrees. Averaging the template scores decides such cells, and their
    low confidence tells the search that the letter is doubtful.

    The tracking session accepts a page only when every cell has a letter. A few cells of a
    real page can stay unreadable, for example in a fold. The session then gets the filler
    letter for them, but the evidence for the search stays empty: the search never uses it.
    """

    FILLER = "X"

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._cells: np.ndarray | None = None

    @staticmethod
    def _cell(readings: Sequence[CellReading], kept: str) -> CellReading:
        valid = [r for r in readings if r.valid]
        if 2 * len(valid) <= len(readings):
            return CellReading()
        letters = {c.char for r in valid for c in r.candidates}
        totals = dict.fromkeys(sorted(letters), 0.0)
        for reading in valid:
            scores = {c.char: c.score for c in reading.candidates}
            lowest = min(scores.values())  # upper bound for letters outside the top three
            for char in totals:
                totals[char] += scores.get(char, lowest) / len(valid)
        ranked = sorted(totals, key=totals.get, reverse=True)
        if kept in totals and totals[ranked[0]] - totals[kept] < KEEP_MARGIN:
            ranked.remove(kept)
            ranked.insert(0, kept)
        support = sum(r.confidence for r in valid if r.char == ranked[0]) / len(readings)
        candidates = tuple(Candidate(char, totals[char]) for char in ranked[:3])
        return CellReading(candidates, max(READER_FLOOR, support))

    def __call__(self, readings: Sequence[np.ndarray]) -> Reading:
        """Fuse matrices of cell readings in tracker axes. A new page forgets old choices."""
        shape = readings[0].shape
        if self._cells is None or not same_letters(self._cells, readings[-1]):
            self._cells = np.full(shape, CellReading(), dtype=object)
        fused = np.full(shape, None, dtype=object)
        for index in np.ndindex(shape):
            known = self._cells[index]
            cell = self._cell([r[index] for r in readings], known.char or "")
            fused[index] = cell if cell.valid else known  # keep what was readable before
        self._cells = fused
        result = adapt_cell_readings(fused)
        unknown = result.letters == ""
        if 0 < unknown.mean() <= MAX_UNREADABLE:
            letters = np.where(unknown, self.FILLER, result.letters)
            confidence = np.where(unknown, READER_FLOOR, result.confidence)
            result = Reading(letters, confidence, np.ones(shape, bool), result.evidence)
        return result


class Refinement:
    """Keeps reading a solved page until the memory of the reader is full.

    The first solution uses few readings, so that it appears early. Later ones average more
    frames, which finds words that share a doubtful letter.
    """

    def __init__(self, reader: BackgroundReader, readings: int) -> None:
        self._reader = reader
        self._readings = readings
        self.reset()

    def reset(self) -> None:
        self._token: object = None
        self._seen = 0
        self._left = 0

    def __call__(self, gray: np.ndarray, result: SessionResult) -> np.ndarray | None:
        """Return new fused cell readings, or None when there is nothing better yet."""
        if result.version != self._token:
            self._token = result.version
            self._seen = self._reader.fusions
            self._left = self._readings
        clear = result.mask is not None and result.mask.coverage <= MAX_UNREADABLE
        if not self._left or not clear or not result.stability.stable:
            return None
        height, width = result.mask.mask_g.shape
        grid = cv2.warpPerspective(gray, np.linalg.inv(result.pose.h_g2f), (width, height))
        self._reader.feed(grid)
        if self._reader.fusions == self._seen:
            return None
        self._seen = self._reader.fusions
        self._left -= 1
        return self._reader.fused.evidence


def empty_reading(grid: np.ndarray) -> Reading:
    shape = grid_shape(grid)
    return Reading(np.full(shape, "", "<U1"), np.zeros(shape), np.zeros(shape, bool))


def build_controller(
    words: Sequence[str], executor: Executor, *, threshold: str = "auto", mirror: bool = False
) -> Controller:
    """Connect all stages. The executor should have one worker."""
    detector = GridDetector(
        threshold, lambda: session.policy.state in (TrackingState.SEARCH, TrackingState.LOST)
    )
    letters = LetterReader(words)
    fusion = LetterFusion()
    session: SteadySession | None = None
    votes = VotingConfig().min_votes
    # The first complete vote is also the first of the confirmations for a replaced page.
    delivery = DeliveryConfig(
        minimum=max(votes, FIRST_READINGS), repeats=votes + IdentityConfig().confirmation_frames - 1
    )
    reader = BackgroundReader(
        letters.read,
        fusion,
        empty_reading,
        same_letters,
        executor,
        delivery,
        track=lambda: session.track if session else 0,
    )
    session = SteadySession(
        detector.detect,
        reader,
        stability=STABILITY,
        session=SessionConfig(min_reader_confidence=READER_FLOOR, min_current_agreement=1.0),
    )

    refinement = Refinement(reader, delivery.window - delivery.minimum)

    def forget() -> None:
        reader.reset()
        refinement.reset()
        fusion.reset()
        executor.submit(letters.reset)  # the direction belongs to the worker

    return Controller(
        detector.prepare,
        session,
        words,
        ArRenderer(mirror=mirror),
        cell_px=CELL_PX,
        low_confidence=LOW_CONFIDENCE,
        refine=refinement,
        on_reset=forget,
    )
