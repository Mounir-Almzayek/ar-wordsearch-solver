"""T4 integration boundary: injected detector and reader, no other task implemented."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from ar_wordsearch.tracking.clarity import ClarityConfig, ClarityObservation, ClearGridGate
from ar_wordsearch.tracking.config import (
    PolicyConfig,
    SessionConfig,
    StabilityConfig,
    TrackingConfig,
)
from ar_wordsearch.tracking.identity import IdentityGate, IdentityStatus
from ar_wordsearch.tracking.models import GrayImage, Matrix, Points, PoseEstimate
from ar_wordsearch.tracking.occlusion import OcclusionEstimate, estimate_occlusion, visible_cells
from ar_wordsearch.tracking.optical_flow import OpticalFlowTracker
from ar_wordsearch.tracking.pose import project_points
from ar_wordsearch.tracking.stability import StabilityGate, StabilityObservation

from .content_lifecycle import ContentLifecycle, ContentVersion, LetterMatrix
from .state import StateInput, TrackingState
from .tracking_policy import TrackingPolicy, WorkRequest
from .voting import TemporalVoter

GridShape = tuple[int, int]


@dataclass(frozen=True)
class Detection:
    """T4 adapter input; G uses raster centers and a consistent text orientation."""

    h_g2f: Matrix
    corners_f: Points
    shape: GridShape
    cell_px: int


@dataclass(frozen=True)
class Reading:
    """Reader adapter output: normalized confidence, empty string for unknown cells."""

    letters: np.ndarray
    confidence: np.ndarray
    visible: np.ndarray


Detector = Callable[[GrayImage], Detection | None]
Reader = Callable[[GrayImage], Reading]


@dataclass(frozen=True)
class SessionResult:
    frame_id: int
    state: TrackingState
    pose: PoseEstimate
    stability: StabilityObservation | None
    mask: OcclusionEstimate | None
    identity: IdentityStatus
    version: ContentVersion | None
    matrix_to_search: LetterMatrix | None
    overlay_allowed: bool
    detection_ran: bool
    reading_ran: bool
    duration_ms: float
    clarity: ClarityObservation | None = None


def _canonical_corners(shape: GridShape, cell_px: int) -> Points:
    rows, cols = shape
    if not all(8 <= size <= 16 for size in shape) or cell_px < 8:
        raise ValueError("Invalid detection dimensions")
    width, height = cols * cell_px, rows * cell_px
    return np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )


def _validate_detection(detection: Detection, tolerance_px: float) -> bool:
    try:
        canonical = _canonical_corners(detection.shape, detection.cell_px)
        if detection.corners_f.shape != (4, 2):
            return False
        projected = project_points(detection.h_g2f, canonical)
        error = np.linalg.norm(projected - detection.corners_f, axis=1)
        return bool(np.max(error) <= tolerance_px)
    except (ValueError, TypeError, np.linalg.LinAlgError):
        return False


def _warp(frame: GrayImage, pose: PoseEstimate, geometry: Detection) -> GrayImage:
    rows, cols = geometry.shape
    return cv2.warpPerspective(
        frame, np.linalg.inv(pose.h_g2f), (cols * geometry.cell_px, rows * geometry.cell_px)
    )


def _quality_roi(frame: GrayImage, corners: Points) -> GrayImage:
    x, y, w, h = cv2.boundingRect(corners)
    return frame[max(0, y) : min(frame.shape[0], y + h), max(0, x) : min(frame.shape[1], x + w)]


class TrackingSession:
    """Owns T4 decisions, not video capture, detection, OCR, search or rendering.

    Call step once per frame. Reference-free visual evidence and independently
    supported reader observations gate bootstrap and replacement automatically.
    An external False can veto reading; True never bypasses visual checks.
    Periodic detector refreshes may update pose, but cannot authorize old content.
    """

    def __init__(
        self,
        detector: Detector,
        reader: Reader,
        *,
        tracking: TrackingConfig | None = None,
        stability: StabilityConfig | None = None,
        policy: PolicyConfig | None = None,
        session: SessionConfig | None = None,
        clarity: ClarityConfig | None = None,
    ) -> None:
        self.config = session or SessionConfig()
        self.detector = detector
        self.reader = reader
        self.tracker = OpticalFlowTracker(tracking)
        self.stability = StabilityGate(stability)
        self.clarity = ClearGridGate(clarity)
        self.policy = TrackingPolicy(policy)
        self.identity = IdentityGate()
        self.content = ContentLifecycle()
        self.reset()

    def reset(self) -> None:
        self.tracker.reset()
        self.stability.reset()
        self.clarity.reset()
        self.policy.reset()
        self.identity.reset()
        self.content.reset()
        self._geometry: Detection | None = None
        self._reference: GrayImage | None = None
        self._matrix: LetterMatrix | None = None
        self._voter: TemporalVoter | None = None
        self._challenge: TemporalVoter | None = None
        self._identity_status = IdentityStatus.UNKNOWN
        self._last_frame = -1

    def _lose(self) -> None:
        self.content.mark_lost()
        self.stability.reset()
        self.clarity.reset()
        self._identity_status = IdentityStatus.UNKNOWN
        if self._voter is not None:
            self._voter.reset()
        if self._challenge is not None:
            self._challenge.reset()

    def _detect(self, frame: GrayImage, frame_id: int, tracked: PoseEstimate) -> PoseEstimate:
        self.policy.record_detection(frame_id)
        candidate = self.detector(frame)
        if candidate is None or not _validate_detection(
            candidate, self.config.detection_tolerance_px
        ):
            return PoseEstimate.failure("detector_no_valid_geometry")
        # A failed refresh must not destroy an otherwise good tracker.
        fresh = OpticalFlowTracker(self.tracker.config)
        pose = fresh.initialize(frame, candidate.h_g2f, candidate.corners_f)
        if not pose.valid:
            return pose
        previous = self._geometry
        if previous is None or (
            previous.shape != candidate.shape or previous.cell_px != candidate.cell_px
        ):
            self._lose()
            self._challenge = TemporalVoter(candidate.shape)
        if tracked.valid and tracked.corners_f is not None:
            diagonal = float(np.linalg.norm(tracked.corners_f[2] - tracked.corners_f[0]))
            discrepancy = float(
                np.max(np.linalg.norm(tracked.corners_f - candidate.corners_f, axis=1))
            )
            tolerance = max(
                self.config.refresh_min_tolerance_px,
                self.config.refresh_diagonal_fraction * diagonal,
            )
            if discrepancy > tolerance:
                # The detector disagrees with tracking: do not trust cached content.
                self._lose()
        self._geometry = candidate
        self.tracker = fresh
        return pose

    def _pose(self, frame: GrayImage, frame_id: int, request: WorkRequest) -> PoseEstimate:
        pose = self.tracker.update(frame) if request.track else PoseEstimate.failure("waiting")
        if request.detect:
            refreshed = self._detect(frame, frame_id, pose)
            if refreshed.valid:
                pose = refreshed
        return pose

    def _read(
        self, grid: GrayImage, visible: np.ndarray, voter: TemporalVoter
    ) -> LetterMatrix | None:
        reading = self.reader(grid)
        if any(
            value.shape != visible.shape
            for value in (reading.letters, reading.confidence, reading.visible)
        ):
            raise ValueError("Reader evidence shape mismatch")
        valid = (
            visible
            & reading.visible.astype(bool)
            & np.isin(reading.letters, list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
            & np.isfinite(reading.confidence)
            & (reading.confidence >= self.config.min_reader_confidence)
            & (reading.confidence <= 1)
        )
        if not valid.all():
            voter.reset()
            return None
        result = voter.update(reading.letters, reading.confidence, valid, stable=True)
        if not result.supported or result.matrix is None:
            return None
        agreement = float(np.mean(reading.letters == np.asarray(result.matrix)))
        return result.matrix if agreement >= self.config.min_current_agreement else None

    def _bootstrap(
        self, grid: GrayImage, geometry: Detection, matrix: LetterMatrix
    ) -> ContentVersion | None:
        version = self.content.accept_matrix(
            matrix, puzzle_id=self.content.puzzle_id, stable=True, verified_clear_initial=True
        )
        if version is not None:
            self._reference = grid.copy()
            self.identity.set_reference(grid, geometry.shape)
            self._matrix = matrix
            self._voter = TemporalVoter(geometry.shape)
            self._challenge = TemporalVoter(geometry.shape)
            self._identity_status = IdentityStatus.SAME
        return version

    def _assess_identity(
        self,
        grid: GrayImage,
        geometry: Detection,
        visible: np.ndarray,
        *,
        stable: bool,
        probe: bool,
        verified_clear: bool,
    ) -> tuple[bool, LetterMatrix | None]:
        """Challenge suspected content without contaminating the committed voter."""
        if self._reference is None or not stable:
            return False, None
        if not probe and self._identity_status is IdentityStatus.SAME:
            return False, None
        shape = geometry.shape
        candidate = None
        if verified_clear:
            if self._challenge is None or self._challenge.shape != shape:
                self._challenge = TemporalVoter(shape)
            candidate = self._read(grid, np.ones(shape, bool), self._challenge)
        elif self._challenge is not None:
            self._challenge.reset()
        mismatch = candidate is not None and candidate != self._matrix
        status = self.identity.observe(
            grid,
            shape,
            np.ones(shape, bool) if verified_clear else visible,
            stable=True,
            content_mismatch=mismatch,
        )
        if status in (IdentityStatus.UNKNOWN, IdentityStatus.SUSPECT) or mismatch:
            self.content.observe_identity(IdentityStatus.SUSPECT)
            self._identity_status = IdentityStatus.SUSPECT
        if status is IdentityStatus.CHANGED and candidate is not None:
            self.content.observe_identity(status)
            self._reference = None
            self._matrix = None
            self._voter = None
            self.identity.reset()
            self._identity_status = status
            return True, candidate
        if status is IdentityStatus.SAME and not mismatch:
            if self._identity_status is IdentityStatus.SAME or candidate == self._matrix:
                self.content.observe_identity(status)
                self._identity_status = status
        return verified_clear, None

    def step(
        self, frame: GrayImage, frame_id: int, *, verified_clear: bool | None = None
    ) -> SessionResult:
        """Process raw unmirrored grayscale; callbacks are synchronous and injected."""
        if frame_id <= self._last_frame:
            raise ValueError("Frame ids must strictly increase")
        if frame.ndim != 2 or frame.dtype != np.uint8 or min(frame.shape) < 8:
            raise ValueError("Expected uint8 grayscale frame")
        self._last_frame = frame_id
        started = perf_counter()
        request = self.policy.request(frame_id, needs_refresh=self.tracker.needs_refresh)
        pose = self._pose(frame, frame_id, request)
        detected = request.detect
        if not pose.valid or self._geometry is None or pose.corners_f is None:
            self._lose()
            state = self.policy.observe(StateInput())
            return SessionResult(
                frame_id,
                state,
                pose,
                None,
                None,
                self._identity_status,
                self.content.version,
                None,
                False,
                detected,
                False,
                (perf_counter() - started) * 1000,
            )
        geometry = self._geometry
        quality = self.stability.update(_quality_roi(frame, pose.corners_f), pose.corners_f)
        grid = _warp(frame, pose, geometry)
        clarity = self.clarity.update(
            grid, geometry.shape, pose.corners_f, frame.shape, stable=quality.stable
        )
        clear = clarity.ready and verified_clear is not False
        mask = None
        visible = clarity.plausible.copy() if clear else np.zeros(geometry.shape, bool)
        if (
            self._reference is not None
            and self._reference.shape == grid.shape
            and self._matrix is not None
            and (len(self._matrix), len(self._matrix[0])) == geometry.shape
        ):
            mask = estimate_occlusion(self._reference, grid, geometry.shape)
            visible = visible_cells(mask, *geometry.shape, geometry.cell_px)
            if not mask.valid:
                self.content.observe_identity(IdentityStatus.SUSPECT)
                self._identity_status = IdentityStatus.SUSPECT
        probe = request.probe_identity
        if probe:
            self.policy.record_probe(frame_id)
        reading_ran, replacement = self._assess_identity(
            grid,
            geometry,
            visible,
            stable=quality.stable,
            probe=probe or detected,
            verified_clear=clear,
        )
        search = None
        changed_identity = replacement is not None
        if replacement is not None and clear:
            if self._bootstrap(grid, geometry, replacement) is not None:
                search = replacement
                mask = estimate_occlusion(grid, grid, geometry.shape)
        if self._reference is None and quality.stable and clear:
            if self._voter is None or self._voter.shape != geometry.shape:
                self._voter = TemporalVoter(geometry.shape)
            candidate = self._read(grid, visible, self._voter)
            reading_ran = True
            if candidate is not None and self._bootstrap(grid, geometry, candidate) is not None:
                search = candidate
                mask = estimate_occlusion(grid, grid, geometry.shape)
        if not quality.stable or not clear:
            if self._reference is None and self._voter is not None:
                self._voter.reset()
            if self._challenge is not None:
                self._challenge.reset()
        state = self.policy.observe(
            StateInput(
                pose_valid=True,
                detection_valid=detected,
                stable=quality.stable,
                matrix_ready=self.content.version is not None,
                identity_suspect=(
                    self._reference is not None and self._identity_status is not IdentityStatus.SAME
                ),
                identity_changed=changed_identity,
            )
        )
        allowed = self.content.can_render(
            self.content.version, pose_valid=pose.valid, mask_valid=mask is not None and mask.valid
        )
        return SessionResult(
            frame_id,
            state,
            pose,
            quality,
            mask,
            self._identity_status,
            self.content.version,
            search,
            allowed,
            detected,
            reading_ran,
            (perf_counter() - started) * 1000,
            clarity,
        )
