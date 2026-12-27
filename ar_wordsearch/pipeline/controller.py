"""One video frame through tracking, search and rendering. No window, file or camera access."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from ar_wordsearch.ar.renderer import ArRenderer, Sheet, Solution
from ar_wordsearch.search.solver import WordResult
from ar_wordsearch.video.source import FramePacket

from .mixed import solve_words

MAX_FRAME = (1280, 720)
SMALL_CELL_PX = 24  # 73% of the letters were right at 17 px and 95% at 29 px


@dataclass(frozen=True)
class FrameMetrics:
    """One row of the measurement file. Empty stages did not run on this frame."""

    frame_id: int
    timestamp: float
    state: str
    prepare_ms: float
    track_ms: float
    search_ms: float | None
    render_ms: float
    detection_ran: bool
    overlay: str
    inliers: int
    reprojection_error_px: float | None
    occluded_share: float | None
    bend_px: float | None = None  # largest bend of the sheet, empty if no printed frame was seen


@dataclass(frozen=True)
class Step:
    """Display frame, its measurements and the smoothed pose, or None without a valid pose."""

    image: np.ndarray
    metrics: FrameMetrics
    h_g2f: np.ndarray | None
    sheet: Sheet | None = None


def fit_frame(bgr: np.ndarray) -> np.ndarray:
    """Shrink large images to 1280x720 without changing their proportions."""
    height, width = bgr.shape[:2]
    scale = min(MAX_FRAME[0] / width, MAX_FRAME[1] / height)
    if scale >= 1:
        return bgr
    size = max(1, round(width * scale)), max(1, round(height * scale))
    return cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)


def advice(result: Any) -> str:
    """Tell the user what the tracking session is waiting for, or how to improve the result."""
    small = result.clarity is not None and 0 < result.clarity.min_cell_px < SMALL_CELL_PX
    if result.state.value == "TRACK":
        return "Letters are small: move the page closer" if small else ""
    if result.stability is None or result.clarity is None:
        return "Show the whole black frame around the letters"
    if not result.clarity.full_grid_visible:
        return "Keep all four corners of the grid in view"
    if not result.stability.stable:
        return "Hold the page still, or put it on a stand"
    if small:
        return "Letters are small: move the page closer"
    if not result.clarity.plausible.all():
        return "Some letters are unclear: move closer, avoid glare and shadows"
    return "Reading the letters, please wait"


def quality(results: Sequence[WordResult]) -> tuple[int, int]:
    """More words are better, then more words without doubt."""
    return sum(bool(r.hits) for r in results), sum(r.status == "EXACT" for r in results)


def annotate(
    frame: np.ndarray, result: Any, shape: tuple[int, int] | None, sheet: Sheet | None = None
) -> np.ndarray:
    """Debug view: tracked outline, first corner and cells considered covered."""
    frame = frame.copy()
    if not result.pose.valid:
        return frame
    corners = np.asarray(result.pose.corners_f, np.float64)
    ends = np.roll(corners, -1, axis=0)
    outline = np.concatenate([np.linspace(a, b, 12) for a, b in zip(corners, ends)])
    if sheet is not None:
        corners, outline = sheet.bend(corners), sheet.bend(outline)
    corners, outline = (np.rint(points).astype(np.int32) for points in (corners, outline))
    cv2.polylines(frame, [outline], True, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.circle(frame, corners[0].tolist(), 7, (0, 0, 255), cv2.FILLED, cv2.LINE_AA)
    if result.mask is not None and shape is not None:
        rows, cols = shape
        p = result.mask.mask_g.shape[0] // rows
        hidden = np.argwhere(result.mask.mask_g[p // 2 :: p, p // 2 :: p])
        if len(hidden):
            centers = (hidden[:, ::-1] + 0.5) * p - 0.5
            points = cv2.perspectiveTransform(centers[None], result.pose.h_g2f)[0]
            points = points if sheet is None else sheet.bend(points)
            for x, y in np.rint(points).astype(int).tolist():
                cv2.drawMarker(frame, (x, y), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
    return frame


class Controller:
    """Connects the injected tracking session with word search and the AR renderer.

    prepare turns a frame into the full grayscale image used by the session.
    session follows the step/reset interface and result fields of the T4 TrackingSession.
    finish receives the pose after each step. sheet returns the bend that prepare removed.
    refine may return better cell readings of the page that is already solved, or None.
    """

    def __init__(
        self,
        prepare: Callable[[FramePacket], np.ndarray],
        session: Any,
        words: Sequence[str],
        renderer: ArRenderer,
        *,
        cell_px: int,
        low_confidence: float | None = None,
        refine: Callable[[np.ndarray, Any], np.ndarray | None] = lambda gray, result: None,
        finish: Callable[[np.ndarray | None], None] = lambda h_g2f: None,
        sheet: Callable[[], Sheet | None] = lambda: None,
        bend: Callable[[], float | None] = lambda: None,
        on_reset: Callable[[], None] = lambda: None,
    ) -> None:
        self.prepare = prepare
        self.session = session
        self.words = tuple(words)
        self.renderer = renderer
        self.cell_px = cell_px
        self.low_confidence = low_confidence
        self.debug = False
        self.searches = 0
        self._refine = refine
        self._finish = finish
        self._sheet = sheet
        self._bend = bend
        self._on_reset = on_reset
        self._notes: tuple[str, ...] = ()

    def reset(self) -> None:
        """Forget the page, its pose and its solution."""
        self.session.reset()
        self.renderer.reset()
        self._on_reset()

    def _better_readings(self, gray: np.ndarray, result: Any) -> np.ndarray | None:
        solution = self.renderer.solution
        if solution is None or solution.token != result.version or not result.overlay_allowed:
            return None
        if all(r.status == "EXACT" for r in solution.results):
            return None
        return self._refine(gray, result)

    def _search(self, letters: Sequence, token: Any, only_better: bool = False) -> None:
        found = solve_words(letters, self.words, low_confidence=self.low_confidence)
        self.searches += 1
        if only_better and quality(found) <= quality(self.renderer.solution.results):
            return
        shape = len(letters), len(letters[0])
        self.renderer.set_solution(Solution(token, shape, self.cell_px, found))

    def step(self, packet: FramePacket, fps: float | None = None) -> Step:
        """Process one packet. Frame ids and timestamps must increase."""
        start = perf_counter()
        frame = fit_frame(packet.bgr)
        packet = FramePacket(packet.frame_id, packet.timestamp, frame)
        gray = self.prepare(packet)
        prepared = perf_counter()
        result = self.session.step(gray, packet.frame_id, timestamp=packet.timestamp)
        self._finish(result.pose.h_g2f if result.pose.valid else None)
        sheet = self._sheet()
        tracked = perf_counter()
        search_ms = None
        if result.matrix_to_search is not None:
            # Candidates allow tolerant search. Letters alone allow exact search only.
            evidence = result.search_evidence
            self._search(result.matrix_to_search if evidence is None else evidence, result.version)
            search_ms = (perf_counter() - tracked) * 1000
        elif (evidence := self._better_readings(gray, result)) is not None:
            self._search(evidence, result.version, only_better=True)
            search_ms = (perf_counter() - tracked) * 1000
        searched = perf_counter()
        solution = self.renderer.solution
        if self.debug:
            frame = annotate(frame, result, solution.shape if solution else None, sheet)
        shown = self.renderer.render(
            frame,
            packet.timestamp,
            h_g2f=result.pose.h_g2f if result.pose.valid else None,
            token=result.version,
            confirmed=result.overlay_allowed,
            occlusion=result.mask,
            sheet=sheet,
            state=result.state.value,
            fps=fps,
            words=self.words,
            hint=advice(result),
            debug=self._notes if self.debug else (),
        )
        done = perf_counter()
        metrics = FrameMetrics(
            frame_id=packet.frame_id,
            timestamp=packet.timestamp,
            state=result.state.value,
            prepare_ms=(prepared - start) * 1000,
            track_ms=(tracked - prepared) * 1000,
            search_ms=search_ms,
            render_ms=(done - searched) * 1000,
            detection_ran=result.detection_ran,
            overlay=shown.reason or "drawn",
            inliers=result.pose.inlier_count,
            reprojection_error_px=result.pose.reprojection_error_px,
            occluded_share=result.mask.coverage if result.mask is not None else None,
            bend_px=self._bend(),
        )
        # Shown on the next frame, because the bar is part of the measured time.
        self._notes = (
            f"prepare {metrics.prepare_ms:.1f}   track {metrics.track_ms:.1f}"
            f"   render {metrics.render_ms:.1f} ms   frame {gray.shape[1]}x{gray.shape[0]}",
            f"overlay {metrics.overlay}   inliers {metrics.inliers}   searches {self.searches}",
        )
        return Step(shown.image, metrics, shown.h_g2f, sheet)
