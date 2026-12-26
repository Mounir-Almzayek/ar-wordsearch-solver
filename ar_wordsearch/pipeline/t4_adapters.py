"""T4-owned adapters for the current T2/T3 interface proposals.

No dependency on a teammate's module, no new shared contract.
"""

import numpy as np

from ar_wordsearch.alphabet import LETTERS
from ar_wordsearch.tracking.photometry import cell_structure
from ar_wordsearch.tracking.pose import project_points

from .t4_session import Detection, GridShape, Reading, _canonical_corners


def adapt_grid_geometry(
    h_g2d: np.ndarray,
    shape: GridShape,
    cell_px: int,
    detection_shape: tuple[int, int],
    frame_shape: tuple[int, int],
) -> Detection:
    """Convert T2 continuous G boundaries and resized D centers to T4 raster/F.

    T2's grid.H_g2f maps continuous cell-boundary coordinates, whereas its
    Detection.corners_f describes the surrounding frame, not the cropped grid.
    Shift G pixel centers by +0.5 before applying that homography. Undo
    OpenCV's resize pixel-center convention with the actual per-axis ratio.
    """
    dh, dw = detection_shape
    fh, fw = frame_shape
    if min(dh, dw, fh, fw) <= 0:
        raise ValueError("Invalid detection/frame shape")
    sx, sy = fw / dw, fh / dh
    d2f = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    centers_to_bounds = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
    matrix = d2f @ np.asarray(h_g2d, dtype=np.float64) @ centers_to_bounds
    corners = project_points(matrix, _canonical_corners(shape, cell_px))
    return Detection(matrix, corners, shape, cell_px)


def adapt_cell_readings(cells: np.ndarray) -> Reading:
    """Retain T3 validity, heuristic confidence and top-three evidence unchanged.

    Pass cells in the tracker G coordinate order. An orientation hypothesis
    ranked in upright text axes must be mapped back to G (rotate indices only)
    before calling this adapter; the live homography then stays unchanged.
    """
    if cells.ndim != 2 or not cells.size:
        raise ValueError("Expected a nonempty matrix of cell readings")
    letters = np.full(cells.shape, "", dtype="<U1")
    confidence = np.zeros(cells.shape, dtype=np.float64)
    visible = np.zeros(cells.shape, dtype=bool)
    for index in np.ndindex(cells.shape):
        cell = cells[index]
        if (
            cell.valid
            and isinstance(cell.char, str)
            and len(cell.char) == 1
            and cell.char in LETTERS
        ):
            score = float(cell.confidence)
            if np.isfinite(score) and 0 <= score <= 1:
                letters[index] = cell.char
                confidence[index] = score
                visible[index] = True
    evidence = cells.copy()
    evidence.setflags(write=False)
    return Reading(letters, confidence, visible, evidence)


class OrientationMemo:
    """Reuse only an independently selected orientation on matching grid texture.

    This caches the quarter-turn decision, never glyph readings or confidence.
    A later uncertain or different grid requires fresh orientation hypotheses.
    Thresholds are deliberately conservative and require live validation.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._reference: np.ndarray | None = None
        self._shape: GridShape | None = None
        self._turns: int | None = None

    def remember(self, grid: np.ndarray, shape: GridShape, turns: int) -> None:
        if turns not in range(4):
            raise ValueError("Expected a quarter-turn")
        self._reference = grid.copy()
        self._shape = shape
        self._turns = turns

    def lookup(self, grid: np.ndarray, shape: GridShape) -> int | None:
        if self._reference is None or self._shape != shape or self._reference.shape != grid.shape:
            return None
        correlation, texture = cell_structure(self._reference, grid, shape)
        matching = (texture >= 8.0) & (correlation >= 0.85)
        return self._turns if float(matching.mean()) >= 0.95 else None
