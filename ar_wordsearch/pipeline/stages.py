"""Builds the application from the T1–T4 modules. Only this file knows their concrete types."""

from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass

import cv2
import numpy as np

from ar_wordsearch.alphabet import word_language
from ar_wordsearch.ar.renderer import ArRenderer
from ar_wordsearch.grid import detect
from ar_wordsearch.recognition.orientation import Orientation, rank_orientations
from ar_wordsearch.recognition.reader import Candidate, CellReading
from ar_wordsearch.tracking.clarity import ClarityConfig
from ar_wordsearch.tracking.config import SessionConfig, StabilityConfig
from ar_wordsearch.tracking.identity import IdentityConfig
from ar_wordsearch.video.preprocess import Settings, ink_mask
from ar_wordsearch.video.source import FramePacket

from .background import BackgroundReader, DeliveryConfig
from .controller import Controller
from .fast_arabic import FastArabicReader
from .fast_reader import FastReader
from .lattice import find_lattice
from .mixed import ARABIC_FONTS, MixedReader, best_per_script, solve_words
from .page import (
    centered_cells,
    flatten_light,
    sharpen_letters,
    turned_window,
    widened_frames,
)
from .sheet import BentSheet, SheetFollower
from .steady_session import SteadySession
from .t4_adapters import adapt_cell_readings, adapt_grid_geometry
from .t4_session import Detection, Reading, SessionResult
from .voting import VotingConfig

CELL_PX = 48
FIRST_READINGS = 5  # found 83% of the words on webcam photos, 3 readings found 77%
MIN_BEND_PX = 2.0  # flatter sheets are used as they are
READER_SCALE = 2  # enlarging cells for the reader removes most unstable letters
DETECTION_WIDTH = 960
# Cells below this confidence may use their other candidates. Measured on webcam photos: 0.4
# finds more words than the 0.3 of the T3 report, while 0.5 starts to invent absent words.
LOW_CONFIDENCE = 0.40
READER_FLOOR = 0.001  # T4 laboratory value, not calibrated on camera video
# The earlier phone/laptop tests calibrated 16/24 px at about 12 FPS.
# Use a bounded 18 Hz reference to preserve the measured 8 px jitter tolerance at 30 Hz.
STABILITY = StabilityConfig(
    enter_motion_px=16.0, exit_motion_px=24.0, motion_reference_fps=18.0, max_motion_scale=1.25
)
MIN_INK = 0.006  # of a cell. The Arabic zero is only a dot.
SAME_LETTERS = 0.7  # share of equal letters; different puzzles share about one in 26
SAME_PAGE = 0.75  # share of the known letters that a partly hidden page must repeat
MAX_OTHER = 0.04  # share of cells that may clearly show another letter
SAME_READINGS = 2  # in a row
KEEP_MARGIN = 0.05  # mean score by which another letter must win to replace a chosen one
MAX_UNREADABLE = 0.05  # share of cells that may stay unknown without blocking the puzzle
TIE_MARGIN = 1.3  # confidence ratio; the right direction reached 1.7 on both examples


class GridDetector:
    """Prepares every frame, and runs T2 on a T1 ink mask when tracking asks for it.

    A bent sheet is flattened first and the light is normalized. Without the first step T2
    finds no straight frame and the letters leave their cells. Without the second it loses
    the darker part of a page, because it counts rows and columns with a single threshold.

    With "auto", a failed search continues with the next method on the next call. Otsu fails
    when the page and the room differ in brightness. The adaptive method finds such pages, but
    near a hand it can return wrong corners, so a tracked page only uses Otsu. The last method
    enlarges the frame for puzzles whose outer letters almost touch it.

    A page without a closed frame is found by the regular placement of its letters. White
    letters on a dark page are searched in the inverted image. Every later stage then sees
    dark letters on light paper, so only this class knows about the inversion.
    """

    def __init__(
        self, threshold: str = "auto", pose: Callable[[], np.ndarray | None] = lambda: None
    ) -> None:
        # Threshold or "lattice", enlargement of the frame, and whether the image is inverted.
        single = ((threshold, 0.0, False), (threshold, 0.03, False))
        auto = (
            ("adaptive", 0.03, False),
            ("lattice", 0.0, False),
            ("lattice", 0.0, True),
            ("otsu", 0.0, False),
            ("adaptive", 0.0, False),
            ("adaptive", 0.03, True),
        )
        self._methods = auto if threshold == "auto" else single
        self._method = 0
        self._pose = pose  # of the previous frame, or None while searching
        self._detect = detect
        self.reset()

    def reset(self) -> None:
        self._follower = SheetFollower()
        self._frames = 0
        self._inverted = False
        self._shape: tuple[int, int] | None = None  # of a page that was found by its letters
        self._raw: np.ndarray | None = None
        self._gray: np.ndarray | None = None
        self.bend_px: float | None = None  # None if no printed frame was seen
        self.sheet: BentSheet | None = None  # bend that was removed from the present frame

    @staticmethod
    def _small(image: np.ndarray) -> np.ndarray:
        height, width = image.shape
        scale = min(1.0, DETECTION_WIDTH / width)
        size = round(width * scale), max(1, round(height * scale))
        return image if scale == 1 else cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    def prepare(self, packet: FramePacket) -> np.ndarray:
        """Grayscale image of the flattened sheet with normalized light."""
        raw = cv2.cvtColor(packet.bgr, cv2.COLOR_BGR2GRAY)
        pose = self._pose()
        if pose is None:
            self._inverted = self._methods[self._method][2]
        if self._inverted:
            raw = cv2.bitwise_not(raw)
        self._frames += 1
        if pose is not None and self._frames % 2:
            sheet = self._follower.moved(pose)  # the bend changes slowly
        else:
            small = self._small(raw)
            ink = ink_mask(small, Settings(threshold="adaptive"))
            sheet = self._follower.update(ink, small.shape[1] / raw.shape[1], pose)
        self.bend_px = None if sheet is None else sheet.depth_px
        self.sheet = sheet if sheet is not None and self.bend_px >= MIN_BEND_PX else None
        self._raw = raw if self.sheet is None else self.sheet.flatten(raw)
        self._gray = flatten_light(self._raw)
        return self._gray

    def finish(self, h_g2f: np.ndarray | None) -> None:
        """Take the pose that tracking found for the prepared frame."""
        self._follower.locate(h_g2f)

    def detect(self, gray: np.ndarray) -> Detection | None:
        """Detect on a small copy of the frame last given to prepare."""
        if self._raw is None or self._gray is not gray:
            raise ValueError("Expected the frame that was just prepared")
        searching = self._pose() is None
        method, grow, _ = self._methods[self._method] if searching else ("otsu", 0.0, False)
        small = self._small(gray)
        if method == "lattice" or (not searching and self._shape is not None):
            return self._detect_letters(small.shape, gray.shape, searching)
        binary = ink_mask(self._small(self._raw), Settings(threshold=method))
        if searching and self._follower.sheet is not None:
            # Complete a printed frame that is partly hidden by a finger.
            corners = self._follower.sheet.corners * (small.shape[1] / gray.shape[1])
            cv2.polylines(binary, [np.rint(corners).astype(np.int32)], True, 255, 2)
        if grow:
            binary = widened_frames(binary, grow)
        hit = self._detect(small, binary, cell_size=CELL_PX)
        if hit is None or not all(8 <= n <= 16 for n in (hit.grid.rows, hit.grid.cols)):
            if searching:
                self._next_method()
            return None
        self._shape = None
        grid = hit.grid
        shape = grid.rows, grid.cols
        return adapt_grid_geometry(grid.H_g2f, shape, grid.cell_px, small.shape, gray.shape)

    def _next_method(self) -> None:
        self._method = (self._method + 1) % len(self._methods)
        if self._method == 0:
            self._follower.next_choice()

    def _detect_letters(
        self, small: tuple[int, int], full: tuple[int, int], searching: bool
    ) -> Detection | None:
        """Find the grid by its letters. A tracked page must keep its number of cells."""
        found = find_lattice(ink_mask(self._small(self._raw), Settings(threshold="adaptive")))
        if found is None or (not searching and found.shape != self._shape):
            if searching:
                self._next_method()
            return None
        self._shape = found.shape
        return adapt_grid_geometry(found.cells_to_image(CELL_PX), found.shape, CELL_PX, small, full)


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
    a, b = letters_of(first), letters_of(second)
    return float(((a != "") & (a == b)).mean()) >= SAME_LETTERS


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
    """T3 letters in tracker axes, in the text direction that contains the most words.

    The word list tells the alphabet. A cell that stays unreadable with it, such as a digit or
    an Arabic letter on an English page, is read again with the templates of all scripts.
    """

    def __init__(self, words: Sequence[str]) -> None:
        self.words = tuple(dict.fromkeys(words))
        self.language = word_language(self.words)
        self._all = MixedReader()
        self.reader = {
            "en": FastReader,
            "ar": lambda: FastArabicReader(families=ARABIC_FONTS),
            "mixed": lambda: self._all,
        }[self.language]()
        self.reset()

    def reset(self) -> None:
        self._track: int | None = None
        self._turns = 0

    def _count_exact(self, readings: np.ndarray) -> int:
        return sum(result.status == "EXACT" for result in solve_words(readings, self.words))

    def read(self, grid: np.ndarray, track: int) -> np.ndarray | None:
        """Matrix of T3 cell readings, or None when the text direction is unclear.

        The direction is chosen once for each uninterrupted track of a page.
        """
        shape = grid_shape(grid)
        cell_px = CELL_PX * READER_SCALE
        size = shape[1] * cell_px, shape[0] * cell_px
        large = cv2.resize(grid, size, interpolation=cv2.INTER_CUBIC)
        if self.language != "en":
            # Keep detached Arabic dots inside the original cell; do not recenter on its body.
            padded = large
            windows = [
                (c * cell_px, r * cell_px, (c + 1) * cell_px, (r + 1) * cell_px)
                for r in range(shape[0])
                for c in range(shape[1])
            ]
        else:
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
        upright = self._cells([turned_window(w, padded.shape, turns) for w in windows], shape)
        cells = self.reader.read(np.rot90(padded, turns), upright)
        if self.language != "mixed":
            plain = np.rot90(large, turns)
            for index in np.argwhere([[not cell.valid for cell in row] for row in cells]):
                row, col = map(int, index)
                window = col * cell_px, row * cell_px, (col + 1) * cell_px, (row + 1) * cell_px
                x, y, right, bottom = turned_window(window, large.shape, turns)
                cells[row, col] = self._all.read_foreign(plain[y:bottom, x:right], self.language)
        return cells

    @staticmethod
    def _cells(windows: Sequence[tuple], shape: tuple[int, int]) -> list[Region]:
        return [Region(i // shape[1], i % shape[1], w) for i, w in enumerate(windows)]


class LetterFusion:
    """Soft voting over several readings of one page.

    Similar letters such as O and Q flip between frames, and on a 16x16 page some cell
    almost always disagrees. Averaging the template scores decides such cells, and their
    low confidence tells the search that the letter is doubtful.

    Unreadable cells remain unknown and cannot establish a full page identity.
    """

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
        candidates = best_per_script(Candidate(char, totals[char]) for char in ranked)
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
        return adapt_cell_readings(fused)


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


class PageCheck:
    """Recognizes a known page of which a part is hidden, for example under the thumbs.

    Several readings in a row must repeat most of the letters. A hidden cell is rarely read as
    another clear letter, so more than a few of those mean that this is another page. Pages
    under two thumbs repeated at least 89% of their letters, other puzzles at most 6%.
    """

    def __init__(self, reader: BackgroundReader) -> None:
        self._reader = reader
        self.reset()

    def reset(self) -> None:
        self._seen = 0
        self._agreed = 0

    def __call__(self, grid: np.ndarray, matrix: Sequence[Sequence[str]]) -> np.ndarray | None:
        """Feed a rectified grid. Return the uncovered cells, or None if the page is unknown.

        A cell counts as uncovered if it and its neighbors show the known letters.
        """
        self._reader.feed(grid)
        cells, count = self._reader.newest, self._reader.readings
        if count < self._seen:  # a new track
            self.reset()
        if cells is None or count == self._seen:
            return None
        self._seen = count
        known = np.array(matrix)
        self._agreed = self._agreed + 1 if self._agrees(cells, known) else 0
        if self._agreed < SAME_READINGS:
            return None
        same = (letters_of(cells) == known).astype(np.uint8)
        return cv2.erode(same, np.ones((3, 3), np.uint8)).astype(bool)

    @staticmethod
    def _agrees(cells: np.ndarray, known: np.ndarray) -> bool:
        if cells.shape != known.shape:
            return False
        letters = letters_of(cells)
        sure = np.array([[cell.confidence >= LOW_CONFIDENCE for cell in row] for row in cells])
        other = sure & (letters != "") & (letters != known)
        return bool((letters == known).mean() >= SAME_PAGE and other.mean() <= MAX_OTHER)


def empty_reading(grid: np.ndarray) -> Reading:
    shape = grid_shape(grid)
    return Reading(np.full(shape, "", "<U1"), np.zeros(shape), np.zeros(shape, bool))


def build_controller(
    words: Sequence[str],
    executor: Executor,
    *,
    threshold: str = "auto",
    mirror: bool = False,
) -> Controller:
    """Connect all stages. The executor should have one worker."""
    detector = GridDetector(threshold, lambda: session.last_matrix if session else None)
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
    check = PageCheck(reader)
    session = SteadySession(
        detector.detect,
        reader,
        same_page=check,
        stability=STABILITY,
        clarity=ClarityConfig(min_ink_fraction=MIN_INK),
        session=SessionConfig(min_reader_confidence=READER_FLOOR, min_current_agreement=1.0),
    )

    refinement = Refinement(reader, delivery.window - delivery.minimum)

    def forget() -> None:
        reader.reset()
        refinement.reset()
        check.reset()
        fusion.reset()
        detector.reset()
        executor.submit(letters.reset)  # the direction belongs to the worker

    return Controller(
        detector.prepare,
        session,
        words,
        ArRenderer(mirror=mirror),
        cell_px=CELL_PX,
        low_confidence=LOW_CONFIDENCE,
        refine=refinement,
        finish=detector.finish,
        sheet=lambda: detector.sheet,
        bend=lambda: detector.bend_px,
        on_reset=forget,
    )
