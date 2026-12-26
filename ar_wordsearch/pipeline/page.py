"""Image preparation for real paper: uneven light, tight frames and wavy sheets. NumPy and OpenCV only."""

import cv2
import numpy as np

PAPER = 230  # gray level of blank paper after normalization
_WORK_WIDTH = 320


def flatten_light(gray: np.ndarray) -> np.ndarray:
    """Divide a uint8 image by its estimated background, so that all paper gets one brightness.

    The background is a morphological closing, which removes dark strokes, followed by two box
    blurs, which are close to a Gaussian blur and faster. It is computed on a small copy, because light changes slowly across a page.
    """
    height, width = gray.shape
    scale = min(1.0, _WORK_WIDTH / width)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    smooth = cv2.blur(cv2.blur(closed, (13, 13)), (13, 13))
    background = cv2.max(cv2.resize(smooth, (width, height)), 1)
    return cv2.divide(gray, background, scale=PAPER)


def widened_frames(ink: np.ndarray, grow: float, min_area: float = 0.02) -> np.ndarray:
    """Draw every large four-sided contour of an ink mask again, enlarged about its center.

    T2 refuses frames that are closer to the letters than about a quarter of a cell.
    """
    result = np.zeros_like(ink)
    contours, _ = cv2.findContours(ink, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) < min_area * ink.size:
            continue
        quad = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        points = quad.reshape(4, 2).astype(np.float64)
        center = points.mean(axis=0)
        moved = np.rint(center + (points - center) * (1 + grow)).astype(np.int32)
        cv2.polylines(result, [moved], True, 255, 2)
    return result


def centered_cells(
    grid: np.ndarray, shape: tuple[int, int], cell_px: int
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Move each cell window onto its letter, because letters shift on wavy paper.

    grid is a rectified image with normalized light. Returns the grid with a blank border and
    one window (x, y, right, bottom) per cell in row order. A cell without exactly one
    letter-sized mark near its center keeps its regular window.
    """
    rows, cols = shape
    border = cell_px // 2
    padded = cv2.copyMakeBorder(
        grid, border, border, border, border, cv2.BORDER_CONSTANT, value=PAPER
    )
    ink = (padded < 0.72 * PAPER).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    marks: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for x, y, w, h, _ in stats[1:count]:
        if not (0.2 * cell_px <= h <= 0.9 * cell_px and w <= 0.95 * cell_px):
            continue
        cx, cy = x + w / 2, y + h / 2
        row, col = int((cy - border) // cell_px), int((cx - border) // cell_px)
        if 0 <= row < rows and 0 <= col < cols:
            marks.setdefault((row, col), []).append((cx, cy))
    windows = []
    for row in range(rows):
        for col in range(cols):
            cx, cy = border + (col + 0.5) * cell_px, border + (row + 0.5) * cell_px
            found = marks.get((row, col), [])
            if len(found) == 1:
                limit = 0.3 * cell_px
                cx += float(np.clip(found[0][0] - cx, -limit, limit))
                cy += float(np.clip(found[0][1] - cy, -limit, limit))
            x, y = round(cx - cell_px / 2), round(cy - cell_px / 2)
            windows.append((x, y, x + cell_px, y + cell_px))
    return padded, windows


def sharpen_letters(grid: np.ndarray, cell_px: int, amount: float = 3.0) -> np.ndarray:
    """Unsharp mask followed by a light blur, sized for letters in cells of cell_px.

    A soft webcam image fills the gaps of letters such as N and B. The final blur removes
    the camera noise that sharpening makes stronger.
    """
    blurred = cv2.GaussianBlur(grid, (0, 0), cell_px / 24)
    sharp = cv2.addWeighted(grid, 1 + amount, blurred, -amount, 0)
    return cv2.GaussianBlur(sharp, (0, 0), cell_px / 64)


def turned_window(
    window: tuple[int, int, int, int], shape: tuple[int, int], turns: int
) -> tuple[int, int, int, int]:
    """Same window after turning an image of this (height, width) counterclockwise."""
    height, width = shape
    x, y, right, bottom = window
    for _ in range(turns % 4):
        x, y, right, bottom = y, width - right, bottom, width - x
        height, width = width, height
    return x, y, right, bottom
