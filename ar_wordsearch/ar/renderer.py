"""T5 entry point: decides whether the solution may be shown and builds the display frame."""

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from .canvas import CanvasConfig, Overlay, Result, draw_overlay
from .hud import Status, draw_status
from .projection import (
    PoseSmoother,
    SmootherConfig,
    composite,
    pose_from_corners,
    project_corners,
)


class Sheet(Protocol):
    """Bend of the paper that was removed before tracking."""

    def bend(self, points: np.ndarray) -> np.ndarray:
        """Move image points of the flat page to the bent sheet."""

    def curve(self, layer: np.ndarray, origin: tuple[int, int] = (0, 0)) -> np.ndarray:
        """Bend a layer that was drawn for the flat page. origin is its place in the frame."""


class Occlusion(Protocol):
    """Canonical mask from tracking. True means covered; invalid means unknown."""

    mask_g: np.ndarray
    valid: bool


@dataclass(frozen=True)
class Solution:
    """Search results bound to the content token they were computed for."""

    token: Hashable
    shape: tuple[int, int]
    cell_px: int
    results: tuple[Result, ...]


@dataclass(frozen=True)
class Rendered:
    """Display frame. reason explains why the overlay is hidden, empty when drawn."""

    image: np.ndarray
    reason: str
    h_g2f: np.ndarray | None

    @property
    def drawn(self) -> bool:
        return not self.reason


class ArRenderer:
    """Keeps the canonical layer and the smoothed pose between frames."""

    def __init__(
        self,
        *,
        mirror: bool = False,
        canvas: CanvasConfig = CanvasConfig(),
        smoother: SmootherConfig = SmootherConfig(),
    ) -> None:
        self.mirror = mirror
        self.canvas = canvas
        self.smoother = PoseSmoother(smoother)
        self.redraws = 0
        self.reset()

    def reset(self) -> None:
        self.smoother.reset()
        self.solution: Solution | None = None
        self._overlay: Overlay | None = None
        self._content: tuple | None = None

    def set_solution(self, solution: Solution | None) -> None:
        """Store the latest results. The layer is redrawn only when its content differs."""
        if solution is not None:
            content = solution.shape, solution.cell_px, solution.results
            if content != self._content:
                self._overlay = draw_overlay(
                    solution.results, solution.shape, solution.cell_px, self.canvas
                )
                self._content = content
                self.redraws += 1
        self.solution = solution

    def render(
        self,
        frame: np.ndarray,
        timestamp: float,
        *,
        h_g2f: np.ndarray | None,
        token: Hashable | None,
        occlusion: Occlusion | None,
        state: str,
        sheet: Sheet | None = None,
        confirmed: bool = True,
        fps: float | None = None,
        words: Sequence[str] = (),
        hint: str = "",
        debug: Sequence[str] = (),
    ) -> Rendered:
        """Compose overlay, mirror once, then draw the bar. The input frame is not modified.

        h_g2f is the raw pose of this frame or None. token identifies the last accepted
        content, or None. confirmed is False while tracking doubts that it is still the same
        page: strokes are hidden but the bar keeps the words, so it does not flicker.
        With a bent sheet, h_g2f belongs to the flattened frame and the strokes are bent back.
        Pass an all-False mask when nothing is covered; a missing or invalid mask hides the
        overlay instead of assuming clear cells.
        """
        solution = self.solution
        current = solution is not None and token is not None and solution.token == token
        pose, reason = None, ""
        if solution is None:
            reason = "no solution"
        elif not current:
            reason = "stale solution"
        elif not confirmed:
            reason = "unconfirmed page"
        if solution is not None:
            corners = project_corners(h_g2f, solution.shape, solution.cell_px)
            if corners is None:
                self.smoother.reset()
                reason = "invalid pose"
            else:
                smooth = self.smoother.update(corners, timestamp)
                pose = pose_from_corners(smooth, solution.shape, solution.cell_px)
                if project_corners(pose, solution.shape, solution.cell_px) is None:
                    pose, reason = None, "invalid pose"
        if not reason and (occlusion is None or not occlusion.valid):
            reason = "unknown occlusion"
        if reason:
            image = frame.copy()
        else:
            curve = None if sheet is None else sheet.curve
            image = composite(frame, self._overlay, pose, occlusion.mask_g, curve)
        if self.mirror:
            image = cv2.flip(image, 1)
        results = solution.results if current else None
        draw_status(image, Status(state, fps, words, results, hint, debug))
        return Rendered(image, reason, pose)
