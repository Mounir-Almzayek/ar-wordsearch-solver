"""Flattens a bent sheet, using the curved sides of its printed frame. NumPy and OpenCV only."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import cv2
import numpy as np

_DEGREE = 4  # of the polynomial through each side
_MAX_BOW = 0.18  # of a side, relative to the page. The sides of a circle reach 0.21.
_ON_LINE = 0.006  # largest usual distance of a contour point from its side
_MIN_VISIBLE = 0.6  # share of a side that must be visible
_MAX_PIECES = 5  # open lines that are combined in pairs
_MAX_POINTS = 800  # of a contour that are used for the fit
_COARSE = 32  # points per direction at which the bend is computed


@lru_cache(maxsize=4)
def _pixel_grid(height: int, width: int) -> np.ndarray:
    """Read-only (x, y) of every pixel as float32 [H,W,2]."""
    grid = np.stack(np.meshgrid(np.arange(width), np.arange(height)), -1).astype(np.float32)
    grid.setflags(write=False)
    return grid


def _project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2).astype(np.float64), matrix)[:, 0]


@dataclass(frozen=True)
class BentSheet:
    """A frame with four corners and curved sides, in image pixels.

    unit_to_image maps the unit square to the corners TL, TR, BR, BL. sides holds one
    polynomial per side: the distance from the straight side as a function of 0..1 along it,
    for the top, right, bottom and left side.
    """

    unit_to_image: np.ndarray
    sides: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]

    def bend(self, points: np.ndarray) -> np.ndarray:
        """Move [N,2] image points of a flat page to their place on the bent sheet."""
        unit = _project(np.linalg.inv(self.unit_to_image), points)
        u, v = np.clip(unit, 0, 1).T
        top, right, bottom, left = self.sides
        shift = np.stack(
            (
                (1 - u) * np.polyval(left, v) + u * np.polyval(right, v),
                (1 - v) * np.polyval(top, u) + v * np.polyval(bottom, u),
            ),
            axis=1,
        )
        return _project(self.unit_to_image, unit + shift)

    def unbend(self, points: np.ndarray) -> np.ndarray:
        """Inverse of bend. The shift changes slowly, so a few corrections are enough."""
        flat = points = np.asarray(points, np.float64)
        for _ in range(4):
            flat = points - (self.bend(flat) - flat)
        return flat

    @property
    def corners(self) -> np.ndarray:
        return _project(self.unit_to_image, np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]))

    @property
    def depth_px(self) -> float:
        """Largest shift between the flat page and the bent sheet."""
        line = np.linspace(0, 1, 7)
        points = _project(self.unit_to_image, np.stack(np.meshgrid(line, line), -1).reshape(-1, 2))
        return float(np.linalg.norm(self.bend(points) - points, axis=1).max())

    def _remap(self, image: np.ndarray, move, border: int, origin: tuple[int, int]) -> np.ndarray:
        """Resample the surroundings of the page. move maps output points to input points."""
        height, width = image.shape[:2]
        outer = np.array([[-0.2, -0.2], [1.2, -0.2], [1.2, 1.2], [-0.2, 1.2]])
        region = _project(self.unit_to_image, outer) - origin
        x0, y0 = np.clip(np.floor(region.min(axis=0)), 0, (width, height)).astype(int)
        x1, y1 = np.clip(np.ceil(region.max(axis=0)) + 1, 0, (width, height)).astype(int)
        result = image.copy()
        w, h = int(x1 - x0), int(y1 - y0)
        if w < 2 or h < 2:
            return result
        # The shift is smooth. It is computed at a few points and enlarged to all pixels.
        xs = x0 + (np.arange(_COARSE) + 0.5) * w / _COARSE - 0.5
        ys = y0 + (np.arange(_COARSE) + 0.5) * h / _COARSE - 0.5
        points = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2) + origin
        shift = (move(points) - points).reshape(_COARSE, _COARSE, 2).astype(np.float32)
        maps = cv2.resize(shift, (w, h), interpolation=cv2.INTER_LINEAR)
        maps += _pixel_grid(height, width)[y0:y1, x0:x1]
        result[y0:y1, x0:x1] = cv2.remap(image, maps, None, cv2.INTER_LINEAR, None, border)
        return result

    def flatten(self, image: np.ndarray) -> np.ndarray:
        """Return a copy of an image in which the sheet is flat."""
        return self._remap(image, self.bend, cv2.BORDER_REPLICATE, (0, 0))

    def curve(self, layer: np.ndarray, origin: tuple[int, int] = (0, 0)) -> np.ndarray:
        """Return a copy of a layer drawn for the flat page that follows the bent sheet.

        origin is the place of the layer in the image, if it covers only a part.
        """
        return self._remap(layer, self.unbend, cv2.BORDER_CONSTANT, origin)


def _quad(hull: np.ndarray) -> np.ndarray | None:
    """Corners of a roughly four-sided hull, clockwise from the top left."""
    length = cv2.arcLength(hull, True)
    for tolerance in np.arange(0.01, 0.081, 0.005):
        shape = cv2.approxPolyDP(hull, tolerance * length, True)
        if len(shape) <= 4:
            break
    if len(shape) != 4:
        return None
    corners = shape[:, 0].astype(np.float32)
    if cv2.contourArea(corners, oriented=True) < 0:
        corners = corners[::-1]
    return np.roll(corners, -int(np.argmin(corners.sum(axis=1))), axis=0)


def _side(points: np.ndarray, along: int, line: float) -> np.ndarray | None:
    """Polynomial of the distance from a straight side of the unit square.

    A finger on the printed line makes a notch in the contour. Its points are left out.
    """
    if len(points) < 3 * _DEGREE:
        return None
    position, distance = points[:, along], points[:, 1 - along] - line
    if np.ptp(position) < 0.8:
        return None
    # The ends count more, so that the corners stay in place.
    ends = np.where((position < 0.03) | (position > 0.97), 4.0, 1.0)
    weight = ends
    for _ in range(8):
        side = np.polyfit(position, distance, _DEGREE, w=weight)
        error = np.abs(np.polyval(side, position) - distance)
        weight = ends / (1 + (error / _ON_LINE) ** 2)
    on_line = error < 2 * _ON_LINE
    covered = np.unique((position[on_line] * 20).astype(int)).size / 20
    if covered < _MIN_VISIBLE:
        return None
    bow = np.abs(np.polyval(side, np.linspace(0, 1, 21))).max()
    return side if bow <= _MAX_BOW else None


def _fit_sheet(points: np.ndarray, hull: np.ndarray) -> BentSheet | None:
    """Fit four curved sides to the [N,2] points of a printed line."""
    quad = _quad(hull)
    if quad is None:
        return None
    matrix = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), quad)
    if abs(np.linalg.det(matrix)) < 1e-9:
        return None
    points = points[:: 1 + len(points) // _MAX_POINTS]
    flat = _project(np.linalg.inv(matrix), points)
    u, v = flat.T
    nearest = np.abs(np.stack((v, u - 1, v - 1, u))).argmin(axis=0)
    sides = []
    for i, (along, line) in enumerate(((0, 0.0), (1, 1.0), (0, 1.0), (1, 0.0))):
        side = _side(flat[nearest == i], along, line)
        if side is None:
            return None
        sides.append(side)
    return BentSheet(matrix, tuple(sides))


def find_bent_sheets(
    ink: np.ndarray, min_area: float = 0.02, partly_hidden: bool = False
) -> list[BentSheet]:
    """Large four-sided shapes in a uint8 ink mask whose sides may be curved, largest first.

    A finger as bright as the paper leaves a gap in the printed line, and two thumbs can cut
    it into two pieces. With partly_hidden, such open lines are accepted too.
    """
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    shapes, pieces = [], []
    for contour in contours:
        width, height = cv2.boundingRect(contour)[2:]
        if max(width, height) ** 2 < min_area * ink.size:
            continue
        hull = cv2.convexHull(contour)
        if cv2.contourArea(contour) >= max(min_area * ink.size, 0.8 * cv2.contourArea(hull)):
            shapes.append((contour[:, 0], hull))
        elif partly_hidden:
            pieces.append((cv2.arcLength(hull, True), contour[:, 0]))
    longest = [points for _, points in sorted(pieces, key=lambda item: -item[0])[:_MAX_PIECES]]
    for group in (*combinations(longest, 1), *combinations(longest, 2)):
        points = np.concatenate(group)
        shapes.append((points, cv2.convexHull(points)))
    found = []
    for points, hull in shapes:
        area = cv2.contourArea(hull)
        sheet = _fit_sheet(points, hull) if area >= min_area * ink.size else None
        if sheet is not None:
            found.append((area, sheet))
    return [sheet for _, sheet in sorted(found, key=lambda item: -item[0])]


class SheetFollower:
    """Chooses the printed frame among all shapes and follows it from frame to frame.

    While tracking, the shape next to the previous one is used. If a hand hides part of the
    frame, the last bend moves along with the tracked page.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sheet: BentSheet | None = None
        self._on_grid: np.ndarray | None = None  # unit square to grid, for a hidden frame
        self._choice = 0

    def next_choice(self) -> None:
        """The present shape contains no puzzle: try another one."""
        self._choice += 1

    def moved(self, h_g2f: np.ndarray) -> BentSheet | None:
        """The last sheet at the last pose, without looking at the new frame."""
        if self.sheet is not None and self._on_grid is not None:
            self.sheet = BentSheet(h_g2f @ self._on_grid, self.sheet.sides)
        return self.sheet

    def update(self, ink: np.ndarray, scale: float, h_g2f: np.ndarray | None) -> BentSheet | None:
        """Find the sheet in an ink mask of the given scale. h_g2f is the last pose, or None."""
        if h_g2f is None:
            self._on_grid = None
            shapes = self._shapes(ink, scale, partly_hidden=True)
            # The frame around the letters is usually the smallest shape.
            self.sheet = shapes[-1 - self._choice % len(shapes)] if shapes else None
            return self.sheet
        if self.moved(h_g2f) is None:
            return None
        near = self._nearest(self._shapes(ink, scale, partly_hidden=False))
        near = near or self._nearest(self._shapes(ink, scale, partly_hidden=True))
        if near is not None:
            sides = tuple(0.5 * (a + b) for a, b in zip(self.sheet.sides, near.sides))
            self.sheet = BentSheet(near.unit_to_image, sides)
        return self.sheet

    @staticmethod
    def _shapes(ink: np.ndarray, scale: float, partly_hidden: bool) -> list[BentSheet]:
        enlarge = np.diag((1 / scale, 1 / scale, 1.0))
        found = find_bent_sheets(ink, partly_hidden=partly_hidden)
        return [BentSheet(enlarge @ shape.unit_to_image, shape.sides) for shape in found]

    def _nearest(self, shapes: list[BentSheet]) -> BentSheet | None:
        """The shape next to the present one, or None if all are too far away."""
        before = self.sheet.corners
        limit = 0.06 * float(np.linalg.norm(before[2] - before[0]))
        distances = [np.linalg.norm(shape.corners - before, axis=1).max() for shape in shapes]
        best = int(np.argmin(distances)) if shapes else -1
        return shapes[best] if shapes and distances[best] < limit else None

    def locate(self, h_g2f: np.ndarray | None) -> None:
        """Remember where the frame lies on the grid after the pose of this frame is known."""
        if h_g2f is not None and self.sheet is not None:
            self._on_grid = np.linalg.inv(h_g2f) @ self.sheet.unit_to_image
