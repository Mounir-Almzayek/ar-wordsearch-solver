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
from ar_wordsearch.recognition.reader import Candidate, CellReading, Reader
from ar_wordsearch.search.solver import solve
from ar_wordsearch.tracking.config import SessionConfig, StabilityConfig
from ar_wordsearch.tracking.identity import IdentityConfig
from ar_wordsearch.tracking.photometry import cell_structure
from ar_wordsearch.video.preprocess import Processed, Settings, ink_mask, preprocess
from ar_wordsearch.video.source import FramePacket

from .background import BackgroundReader, DeliveryConfig
from .controller import Controller
from .state import TrackingState
from .t4_adapters import OrientationMemo, adapt_cell_readings, adapt_grid_geometry
from .t4_session import Detection, Reading, TrackingSession
from .voting import VotingConfig

CELL_PX = 48
READER_SCALE = 2  # enlarging cells for the reader removes most unstable letters
DETECTION_WIDTH = 960
LOW_CONFIDENCE = 0.30  # T3 report value: cells below it may use their other candidates
READER_FLOOR = 0.001  # T4 laboratory value, not calibrated on camera video
# The T4 default of 1.2 px per frame never accepts a page held by hand (measured: 1 to 9 px).
# T4 still rejects unsharp frames, and at least three readings must agree.
STABILITY = StabilityConfig(enter_motion_px=10.0, exit_motion_px=14.0)
KEEP_MARGIN = 0.05  # mean score by which another letter must win to replace a chosen one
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
    """T1 preprocessing on every frame and T2 detection when tracking asks for it.

    With "auto", a failed search is repeated with the other threshold method. Otsu fails when
    a window behind the page is much brighter than the page. The adaptive method finds such
    pages, but near a hand it can return wrong corners, so a tracked page only uses Otsu.
    """

    def __init__(
        self, threshold: str = "auto", searching: Callable[[], bool] = lambda: True
    ) -> None:
        self._methods = ("otsu", "adaptive") if threshold == "auto" else (threshold,)
        self._method = 0
        self._searching = searching
        self.settings = self._settings(self._methods[0])
        self._detect = _load_t2()
        self._data: Processed | None = None

    @staticmethod
    def _settings(threshold: str) -> Settings:
        return Settings(width=DETECTION_WIDTH, threshold=threshold)

    def prepare(self, packet: FramePacket) -> np.ndarray:
        self._data = preprocess(packet, self.settings)
        return self._data.gray_full

    def detect(self, gray: np.ndarray) -> Detection | None:
        """Detect on the small image of the frame last given to prepare."""
        data = self._data
        if data is None or data.gray_full is not gray:
            raise ValueError("Expected the frame that was just prepared")
        # T1 thresholds the full image, while T2 needs a mask of the small one.
        searching = self._searching()
        method = self._methods[self._method if searching else 0]
        binary = ink_mask(data.gray_small, self._settings(method))
        hit = self._detect(data.gray_small, binary, cell_size=CELL_PX)
        if hit is None or not all(8 <= n <= 16 for n in (hit.grid.rows, hit.grid.cols)):
            if searching:
                self._method = (self._method + 1) % len(self._methods)
            return None
        grid = hit.grid
        shape = grid.rows, grid.cols
        return adapt_grid_geometry(
            grid.H_g2f, shape, grid.cell_px, data.gray_small.shape, gray.shape
        )


@dataclass(frozen=True)
class Region:
    """Cell bounds expected by the T3 reader: x, y, right, bottom."""

    row: int
    col: int
    bounds_g: tuple[int, int, int, int]


def regions(shape: tuple[int, int], cell_px: int) -> list[Region]:
    p = cell_px
    return [
        Region(r, c, (c * p, r * p, (c + 1) * p, (r + 1) * p))
        for r in range(shape[0])
        for c in range(shape[1])
    ]


def grid_shape(grid: np.ndarray) -> tuple[int, int]:
    return grid.shape[0] // CELL_PX, grid.shape[1] // CELL_PX


def same_page(first: np.ndarray, second: np.ndarray) -> bool:
    """Compare rectified grids cell by cell, with the thresholds of the T4 orientation memo."""
    if first.shape != second.shape:
        return False
    correlation, texture = cell_structure(first, second, grid_shape(first))
    return float(((texture >= 8.0) & (correlation >= 0.85)).mean()) >= 0.95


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
        self.reader = Reader()
        self.memo = OrientationMemo()

    def _count_exact(self, readings: np.ndarray) -> int:
        return sum(result.status == "EXACT" for result in solve(readings, self.words))

    def read(self, grid: np.ndarray) -> np.ndarray | None:
        """Matrix of T3 cell readings, or None when the text direction is unclear."""
        shape = grid_shape(grid)
        cell_px = CELL_PX * READER_SCALE
        size = shape[1] * cell_px, shape[0] * cell_px
        large = cv2.resize(grid, size, interpolation=cv2.INTER_CUBIC)
        turns = self.memo.lookup(grid, shape)
        if turns is None:
            best = choose_direction(
                rank_orientations(self.reader, large, regions(shape, cell_px), self._count_exact)
            )
            if best is None:
                return None
            turns, readings = best.turns_ccw, best.readings
            self.memo.remember(grid, shape, turns)
        else:
            upright = np.rot90(large, turns)
            upright_shape = shape[::-1] if turns % 2 else shape
            readings = self.reader.read(upright, regions(upright_shape, cell_px))
        # Search covers all directions, so letters return to tracker axes and H stays unchanged.
        return np.rot90(readings, -turns)


class LetterFusion:
    """Soft voting over several readings of one page.

    Similar letters such as O and Q flip between frames, and on a 16x16 page some cell
    almost always disagrees. Averaging the template scores decides such cells, and their
    low confidence tells the search that the letter is doubtful.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._page: np.ndarray | None = None
        self._letters: np.ndarray | None = None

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

    def __call__(self, grid: np.ndarray, readings: Sequence[np.ndarray]) -> Reading:
        """Fuse matrices of cell readings in tracker axes. A new page forgets old choices."""
        if self._page is None or not same_page(self._page, grid):
            self._letters = np.full(readings[0].shape, "", "<U1")
        fused = np.full(readings[0].shape, None, dtype=object)
        for index in np.ndindex(fused.shape):
            fused[index] = self._cell([r[index] for r in readings], str(self._letters[index]))
        result = adapt_cell_readings(fused)
        self._page, self._letters = grid.copy(), result.letters
        return result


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
    votes = VotingConfig().min_votes
    # The first complete vote is also the first of the confirmations for a replaced page.
    delivery = DeliveryConfig(
        minimum=votes, repeats=votes + IdentityConfig().confirmation_frames - 1
    )
    reader = BackgroundReader(letters.read, fusion, empty_reading, same_page, executor, delivery)
    session = TrackingSession(
        detector.detect,
        reader,
        stability=STABILITY,
        session=SessionConfig(min_reader_confidence=READER_FLOOR, min_current_agreement=1.0),
    )

    def forget() -> None:
        reader.reset()
        fusion.reset()
        executor.submit(letters.memo.reset)  # the memo belongs to the worker

    return Controller(
        detector.prepare,
        session,
        words,
        ArRenderer(mirror=mirror),
        cell_px=CELL_PX,
        low_confidence=LOW_CONFIDENCE,
        on_reset=forget,
    )
