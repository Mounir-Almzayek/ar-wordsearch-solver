"""T5 overlay demo on a generated page with a known pose. No camera, detector or reader needed."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ar_wordsearch.ar.canvas import cell_center
from ar_wordsearch.ar.projection import grid_corners, pose_from_corners
from ar_wordsearch.ar.renderer import ArRenderer, Solution
from ar_wordsearch.metrics.timing import FrameRates
from ar_wordsearch.search.solver import DIRECTIONS, load_words, solve

FRAME = (720, 1280)
TITLE = "T5 | p pause   o hand   d debug   m mirror   r reset   q quit"


@dataclass(frozen=True)
class Letter:
    char: str
    score: float


@dataclass(frozen=True)
class SimulatedReading:
    """Stands in for the T3 reader. Scores are invented for the demo only."""

    candidates: tuple[Letter, ...]
    confidence: float
    valid: bool = True


@dataclass(frozen=True)
class SimulatedMask:
    mask_g: np.ndarray
    valid: bool = True


def make_puzzle(words: Sequence[str], shape: tuple[int, int], seed: int) -> np.ndarray:
    """Random letters with each word planted once in a random direction."""
    rng = np.random.default_rng(seed)
    grid = np.full(shape, "", dtype="<U1")
    for word in sorted(dict.fromkeys(words), key=len, reverse=True):
        for _ in range(5000):
            dr, dc = DIRECTIONS[rng.integers(8)]
            row, col = (int(rng.integers(n)) for n in shape)
            path = [(row + i * dr, col + i * dc) for i in range(len(word))]
            if all(0 <= r < shape[0] and 0 <= c < shape[1] for r, c in path) and all(
                grid[cell] in ("", letter) for cell, letter in zip(path, word)
            ):
                for cell, letter in zip(path, word):
                    grid[cell] = letter
                break
        else:
            raise ValueError(f"Cannot place {word} in a {shape[0]}x{shape[1]} grid")
    letters = rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), shape)
    return np.where(grid == "", letters, grid)


def simulate_reading(grid: np.ndarray, doubtful: str) -> list[list[SimulatedReading]]:
    """Perfect letters, except that one letter of one word has its true value ranked second."""
    readings = [[SimulatedReading((Letter(str(c), 0.9),), 0.9) for c in row] for row in grid]
    hits = solve(["".join(row) for row in grid], [doubtful])[0].hits
    if not hits:
        raise ValueError(f"{doubtful} is not in the puzzle")
    row, col = hits[0].path[1]
    truth = str(grid[row, col])
    wrong = "Q" if truth != "Q" else "O"
    readings[row][col] = SimulatedReading((Letter(wrong, 0.52), Letter(truth, 0.50)), 0.1)
    return readings


def draw_page(grid: np.ndarray, cell_px: int, margin: int) -> np.ndarray:
    """White page with a black frame and one centered capital letter per cell."""
    rows, cols = grid.shape
    page = np.full((rows * cell_px + 2 * margin, cols * cell_px + 2 * margin, 3), 250, np.uint8)
    size = cell_px / 48
    for (row, col), letter in np.ndenumerate(grid):
        (w, h), _ = cv2.getTextSize(str(letter), cv2.FONT_HERSHEY_DUPLEX, size, 2)
        x, y = cell_center(row, col, cell_px)
        place = round(x + margin - w / 2), round(y + margin + h / 2)
        cv2.putText(
            page, str(letter), place, cv2.FONT_HERSHEY_DUPLEX, size, (20, 20, 20), 2, cv2.LINE_AA
        )
    low = margin - 4, margin - 4
    high = margin + cols * cell_px + 3, margin + rows * cell_px + 3
    cv2.rectangle(page, low, high, (0, 0, 0), 4)
    return page


def camera_corners(
    shape: tuple[int, int], cell_px: int, angle: float, tilt: float, size: float, center=(640, 390)
) -> np.ndarray:
    """Corners [4,2] seen by a pinhole camera. Angles in degrees, size in pixels per cell."""
    corners = grid_corners(shape, cell_px)
    page = np.column_stack((corners - corners.mean(axis=0), np.zeros(4))) * size / cell_px
    a, t = np.radians((angle, tilt))
    spin = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    lean = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    focal = 1200.0
    camera = page @ (lean @ spin).T + (0, 0, focal)
    return camera[:, :2] * focal / camera[:, 2:] + center


class Scene:
    """Generated page, its true pose at any time and a moving hand."""

    def __init__(self, words: Sequence[str], shape=(12, 12), cell_px=48, seed=7) -> None:
        if len(words) < 3:
            raise ValueError("Expected at least three words")
        self.words, self.shape, self.cell_px = tuple(words), shape, cell_px
        # The last word is left out on purpose, and the one before it is hard to read.
        self.grid = make_puzzle([w for w in words if w != words[-1]], shape, seed)
        self.readings = simulate_reading(self.grid, words[-2])
        self.margin = cell_px
        self.page = draw_page(self.grid, cell_px, self.margin)

    def solution(self) -> Solution:
        results = solve(self.readings, self.words, low_confidence=0.3)
        return Solution(1, self.shape, self.cell_px, results)

    def corners(self, time: float) -> np.ndarray:
        """True grid corners during a slow rotation, tilt and approach."""
        cell = 560 / max(self.shape)
        size = cell * (0.85 + 0.15 * np.sin(0.7 * time))
        return camera_corners(
            self.shape, self.cell_px, 25 * np.sin(0.5 * time), 28 * np.sin(0.8 * time), size
        )

    def photograph(self, corners_f: np.ndarray) -> np.ndarray:
        """Project the printed page on a desk colored background."""
        h = pose_from_corners(corners_f, self.shape, self.cell_px)
        m = self.margin
        page_to_grid = np.array([[1, 0, -m], [0, 1, -m], [0, 0, 1]], float)
        frame = np.full((*FRAME, 3), (70, 95, 120), np.uint8)
        cv2.warpPerspective(
            self.page,
            h @ page_to_grid,
            FRAME[::-1],
            dst=frame,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_TRANSPARENT,
        )
        return frame

    def hand(self, time: float) -> np.ndarray:
        """True bool [H,W] silhouette of a hand entering from the right."""
        x = round(800 + 170 * np.sin(1.1 * time))
        y = round(430 + 60 * np.sin(0.6 * time))
        mask = np.zeros(FRAME, np.uint8)
        for dx, dy in ((-150, -70), (-175, -20), (-165, 30), (-130, 75)):
            cv2.line(mask, (x, y), (x + dx, y + dy), 1, 38)
        cv2.ellipse(mask, (x + 30, y), (95, 80), 0, 0, 360, 1, cv2.FILLED)
        cv2.line(mask, (x + 60, y + 10), (FRAME[1] + 100, y + 180), 1, 130)
        return mask.astype(bool)

    def occlusion(self, hand_f: np.ndarray, h_g2f: np.ndarray, touched=0.12) -> SimulatedMask:
        """Ideal tracking mask: a cell is covered as a whole once part of it is hidden."""
        rows, cols, p = *self.shape, self.cell_px
        hand_g = cv2.warpPerspective(
            hand_f.astype(np.float32), np.linalg.inv(h_g2f), (cols * p, rows * p)
        )
        hidden = hand_g.reshape(rows, p, cols, p).mean(axis=(1, 3)) >= touched
        return SimulatedMask(hidden.repeat(p, axis=0).repeat(p, axis=1))


def main() -> None:
    """Show the demo in a window, or save frames when --output is given."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--words", type=Path, default=Path("data/words.txt"))
    parser.add_argument("--rows", type=int, default=12)
    parser.add_argument("--cols", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--noise", type=float, default=0.7, help="corner noise in pixels")
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--output", type=Path, help="save PNG frames here without a window")
    parser.add_argument("--frames", type=int, default=6, help="number of frames to save")
    args = parser.parse_args()
    try:
        if not (8 <= args.rows <= 16 and 8 <= args.cols <= 16) or args.noise < 0 or args.frames < 1:
            raise ValueError("Expected 8 to 16 rows and columns, noise >= 0 and frames >= 1")
        scene = Scene(load_words(args.words), (args.rows, args.cols), seed=args.seed)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    renderer = ArRenderer(mirror=args.mirror)
    renderer.set_solution(scene.solution())
    rng = np.random.default_rng(args.seed)
    rates = FrameRates()
    hand, debug, paused, index = True, False, False, 0
    render_ms = 0.0
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    while True:
        start = perf_counter()
        time = index / 30
        truth = scene.corners(time)
        frame = scene.photograph(truth)
        pose = pose_from_corners(
            truth + rng.normal(0, args.noise, (4, 2)), scene.shape, scene.cell_px
        )
        silhouette = scene.hand(time) if hand else np.zeros(FRAME, bool)
        frame[silhouette] = (120, 150, 205)
        mask = scene.occlusion(silhouette, pose)
        begin = perf_counter()
        shown = renderer.render(
            frame,
            time,
            h_g2f=pose,
            token=1,
            occlusion=mask,
            state="TRACK",
            fps=rates.rolling or None,
            words=scene.words,
            debug=(f"render {render_ms:.1f} ms   layer redraws {renderer.redraws}",)
            if debug
            else (),
        )
        render_ms = (perf_counter() - begin) * 1000
        if args.output:
            if index % 30 == 0 and not cv2.imwrite(
                str(args.output / f"t5_{index:04d}.png"), shown.image
            ):
                raise OSError(f"Cannot write to {args.output}")
            index += 1
            if index > 30 * (args.frames - 1):
                return
            continue
        cv2.imshow(TITLE, shown.image)
        key = cv2.waitKey(1) & 255
        if key in (ord("q"), 27) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("p"):
            paused = not paused
        elif key == ord("o"):
            hand = not hand
        elif key == ord("d"):
            debug = not debug
        elif key == ord("m"):
            renderer.mirror = not renderer.mirror
        elif key == ord("r"):
            renderer.reset()
            renderer.set_solution(scene.solution())
        index += not paused
        rates.add((perf_counter() - start) * 1000)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
