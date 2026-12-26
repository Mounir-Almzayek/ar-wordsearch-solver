"""Tracking session for paper that is moved and bent by hand. Extends T4 without editing it."""

from collections.abc import Callable
from dataclasses import replace

import cv2
import numpy as np

from ar_wordsearch.tracking.identity import IdentityStatus
from ar_wordsearch.tracking.models import GrayImage, PoseEstimate
from ar_wordsearch.tracking.optical_flow import OpticalFlowTracker
from ar_wordsearch.tracking.photometry import cell_structure
from ar_wordsearch.tracking.pose import project_points, valid_quad

from .content_lifecycle import LetterMatrix
from .t4_session import (
    Detector,
    GridShape,
    Reader,
    SessionResult,
    TrackingSession,
    _canonical_corners,
    _warp,
)
from .tracking_policy import WorkRequest

MIN_POINTS = 20
MIN_INLIER_SHARE = 0.4
MAX_ERROR_PX = 2.0  # in the rectified grid
MIN_CORRECTION_PX = 0.5
UNCHANGED = 0.9  # correlation of a cell that only moved or bent a little
FOLLOW_EVERY = 3  # frames between two updates of the reference


class SteadySession(TrackingSession):
    """Five additions to the T4 session.

    Drift: optical flow slides away while the page turns. Every pose is therefore corrected
    against the reference image.

    Loss: T4 fits one flat page from the moment of detection to the present frame and gives
    up when the sheet has bent too far. From one frame to the next it hardly bends, so a lost
    page is continued from the previous frame.

    Bending: cells that still look almost the same are copied into the reference, so that it
    follows the sheet. A hand changes a cell strongly, even when it enters very slowly.

    Doubt: T4 ends a doubt only when the page looks like its reference again. If the letters
    were read again and are all the same, the present look becomes the reference instead.

    Fingers: after a loss T4 confirms a page only when every cell can be read, which never
    happens while thumbs hold it. same_page(grid, letters) may confirm it earlier and returns
    the uncovered cells. Only those become part of the reference.
    """

    def __init__(
        self,
        detector: Detector,
        reader: Reader,
        *,
        same_page: Callable[[GrayImage, LetterMatrix], np.ndarray | None] = lambda grid, m: None,
        **options,
    ) -> None:
        self._same_page = same_page
        super().__init__(detector, reader, **options)

    def reset(self) -> None:
        super().reset()
        self.track = getattr(self, "track", 0) + 1  # changes whenever the page was lost
        self._anchor_image: GrayImage | None = None
        self._anchor_points: np.ndarray | None = None
        self._last_pose: PoseEstimate | None = None
        self._last_view: GrayImage | None = None
        self._grid: GrayImage | None = None
        self._letters = None
        self.continued = 0
        self.renewed = 0
        self.recognized = 0

    @property
    def last_matrix(self) -> np.ndarray | None:
        """Pose of the previous frame, or None when the page is not tracked."""
        return None if self._last_pose is None else self._last_pose.h_g2f

    def step(self, frame: GrayImage, frame_id: int, **options) -> SessionResult:
        self._grid = None
        result = super().step(frame, frame_id, **options)
        self._last_pose = result.pose if result.pose.valid else None
        self._last_view = self._grid if result.pose.valid else None
        if result.overlay_allowed and frame_id % FOLLOW_EVERY == 0:
            self._follow_bending()
        return result

    def _pose(self, frame: GrayImage, frame_id: int, request: WorkRequest) -> PoseEstimate:
        pose = super()._pose(frame, frame_id, request)
        if not pose.valid:
            return pose
        if self._last_pose is None:
            self.track += 1
        corrected = self._without_drift(frame, pose)
        if corrected is None or not self.tracker._adopt_recovery(frame, corrected):
            return pose
        return corrected

    def _continue_pose(self, frame: GrayImage) -> PoseEstimate | None:
        return self._continued(frame)

    def _on_tracking_interrupted(self) -> None:
        # Invalidate the asynchronous reader before a same-frame detector recovery.
        self._last_pose = None
        self._last_view = None
        self._anchor_image = None
        self._anchor_points = None
        # _pose increments track before the first read of a reacquired page.

    def _aligned(
        self,
        frame: GrayImage,
        pose: PoseEstimate,
        image: GrayImage,
        points: np.ndarray,
        levels: int,
    ) -> PoseEstimate | None:
        """Move a pose so that the rectified frame matches a rectified image."""
        geometry = self._geometry
        moved, status, _ = cv2.calcOpticalFlowPyrLK(
            image, _warp(frame, pose, geometry), points, None, winSize=(21, 21), maxLevel=levels
        )
        if moved is None or status is None:
            return None
        found = (status.ravel() == 1) & np.isfinite(moved.reshape(-1, 2)).all(axis=1)
        if found.sum() < MIN_POINTS:
            return None
        shift, inliers = cv2.findHomography(points[found], moved[found], cv2.RANSAC, MAX_ERROR_PX)
        if (
            shift is None
            or inliers is None
            or inliers.sum() < max(MIN_POINTS, MIN_INLIER_SHARE * len(points))
        ):
            return None
        matrix = pose.h_g2f @ shift
        if abs(matrix[2, 2]) < 1e-10:
            return None
        matrix = matrix / matrix[2, 2]
        try:
            corners = project_points(matrix, _canonical_corners(geometry.shape, geometry.cell_px))
        except ValueError:
            return None
        if not valid_quad(corners, frame.shape, self.tracker.config):
            return None
        return replace(pose, h_g2f=matrix, corners_f=corners)

    def _features(self, image: GrayImage) -> np.ndarray | None:
        spacing = 0.4 * self._geometry.cell_px
        points = cv2.goodFeaturesToTrack(image, 200, 0.01, spacing)
        return points if points is not None and len(points) >= MIN_POINTS else None

    def _continued(self, frame: GrayImage) -> PoseEstimate | None:
        """Follow the page from the previous frame after T4 has lost it."""
        pose, view = self._last_pose, self._last_view
        if pose is None or view is None or self._geometry is None:
            return None
        points = self._features(view)
        found = None if points is None else self._aligned(frame, pose, view, points, levels=3)
        if found is None:
            return None
        present = _warp(frame, found, self._geometry)
        correlation, _ = cell_structure(view, present, self._geometry.shape)
        if np.median(correlation) < UNCHANGED:
            return None
        if self._reference is not None and self._reference.shape == present.shape:
            agreement, texture = cell_structure(self._reference, present, self._geometry.shape)
            informative = texture >= 8.0
            if informative.sum() < 8 or np.mean(agreement[informative] >= 0.72) < 0.68:
                return None
        tracker = OpticalFlowTracker(self.tracker.config)
        if not tracker.initialize(frame, found.h_g2f, found.corners_f).valid:
            return None
        self.tracker = tracker
        self.continued += 1
        return found

    def _without_drift(self, frame: GrayImage, pose: PoseEstimate) -> PoseEstimate | None:
        """Return a better pose, or None if the present one is good or cannot be checked."""
        reference, geometry = self._reference, self._geometry
        if reference is None or geometry is None:
            return None
        rows, cols = geometry.shape
        if reference.shape != (rows * geometry.cell_px, cols * geometry.cell_px):
            return None
        if self._anchor_image is not reference:
            self._anchor_image = reference
            self._anchor_points = self._features(reference)
        if self._anchor_points is None:
            return None
        found = self._aligned(frame, pose, reference, self._anchor_points, levels=2)
        if found is None or np.abs(found.corners_f - pose.corners_f).max() < MIN_CORRECTION_PX:
            return None
        return found

    def _follow_bending(self) -> None:
        reference, grid, geometry = self._reference, self._grid, self._geometry
        if reference is None or grid is None or reference.shape != grid.shape:
            return
        correlation, _ = cell_structure(reference, grid, geometry.shape)
        self._update_reference(grid, correlation >= UNCHANGED)

    def _update_reference(self, grid: GrayImage, cells: np.ndarray) -> None:
        """Copy the chosen cells of the present grid into the reference."""
        p = self._geometry.cell_px
        chosen = cells.repeat(p, axis=0).repeat(p, axis=1)
        self._set_reference(np.where(chosen, grid, self._reference), self._geometry.shape)

    def _set_reference(self, image: GrayImage, shape: GridShape) -> None:
        self._reference = image
        self.identity.set_reference(image, shape)

    def _read(self, grid: GrayImage, visible: np.ndarray, voter):
        self._letters = super()._read(grid, visible, voter)
        return self._letters

    def _assess_identity(self, grid: GrayImage, geometry, visible: np.ndarray, **options):
        self._grid = grid
        self._letters = None
        result = super()._assess_identity(grid, geometry, visible, **options)
        same_letters = self._letters is not None and self._letters == self._matrix
        if same_letters and self._identity_status is not IdentityStatus.SAME:
            self._set_reference(grid.copy(), geometry.shape)
            self.content.observe_identity(IdentityStatus.SAME)
            self._identity_status = IdentityStatus.SAME
            self._identity_read_pending = False
            if self._challenge is not None:
                self._challenge.reset()
            self.renewed += 1
        elif self._identity_status is not IdentityStatus.SAME:
            uncovered = self._recognized(grid, options)
            if uncovered is None:
                return result
            self._update_reference(grid, uncovered)
            self.content.observe_identity(IdentityStatus.SAME)
            self._identity_status = IdentityStatus.SAME
            self.recognized += 1
        return result

    def _recognized(self, grid: GrayImage, options: dict) -> np.ndarray | None:
        """Check a page that T4 cannot confirm. Clear pages are left to the strict T4 rule."""
        reference, matrix = self._reference, self._matrix
        if reference is None or matrix is None or reference.shape != grid.shape:
            return None
        if options["verified_clear"] or not options["stable"]:
            return None
        return self._same_page(grid, matrix)
