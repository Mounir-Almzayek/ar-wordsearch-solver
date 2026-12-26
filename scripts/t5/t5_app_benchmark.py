"""Whole application on a scripted scene with known truth. Needs the T2, T3 and T4 modules.

The pages are the two supplied images and a generated puzzle. Motion, noise and the hand are
simulated, so this is controlled evidence and not a camera recording.
"""

import ar_wordsearch.one_thread  # noqa: F401  (as in the application, before NumPy)

# isort: split
import argparse
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, sleep

import cv2
import numpy as np

from ar_wordsearch.ar.canvas import cell_center
from ar_wordsearch.ar.projection import pose_from_corners
from ar_wordsearch.pipeline.stages import build_controller
from ar_wordsearch.search.solver import load_words, solve
from ar_wordsearch.video.source import FramePacket
from scripts.t5.t5_demo import FRAME, Scene, camera_corners

FPS = 30
P = 40  # raster of the truth pages, unrelated to the application


@dataclass(frozen=True)
class Page:
    """Printed page: image, grid corners inside it and the true letters."""

    image: np.ndarray
    corners: np.ndarray
    letters: tuple[str, ...]

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.letters), len(self.letters[0])


@dataclass(frozen=True)
class Shot:
    """One segment of the scene. pose maps 0..1 to angle, tilt and page size."""

    name: str
    seconds: float
    page: Page | None
    pose: Callable[[float], tuple[float, float, float]] = lambda t: (0, 0, 1)
    hand: bool = False


def load_page(case: dict) -> Page:
    """Supplied image with corners and letters transcribed by hand in the T3 fixture."""
    image = cv2.imread(str(Path("data/examples") / case["image"]))
    corners = np.array(case["corners"], np.float64)
    # Shrink first, because warping alone would alias a large scan.
    scale = min(1.0, 480 / np.linalg.norm(corners[1] - corners[0]))
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return Page(image, corners * scale, tuple(case["labels"]))


def generated_page(words: tuple[str, ...], size: int, seed: int) -> Page:
    scene = Scene(words, (size, size), cell_px=P, seed=seed)
    low, high = scene.margin, scene.margin + size * P
    corners = np.array([[low, low], [high, low], [high, high], [low, high]], np.float64) - 0.5
    return Page(scene.page, corners, tuple("".join(row) for row in scene.grid))


def photograph(shot: Shot, t: float, noise: float, rng) -> tuple:
    """Return the BGR frame, true G→F homography or None, and the hand silhouette."""
    frame = np.full((*FRAME, 3), 165, np.uint8)
    truth = None
    hand = np.zeros(FRAME, np.uint8)
    if shot.page is not None:
        page = shot.page
        angle, tilt, zoom = shot.pose(t)
        size = zoom * min(46, 520 / max(page.shape))
        corners_f = camera_corners(page.shape, P, angle, tilt, size)
        truth = pose_from_corners(corners_f, page.shape, P)
        warp = cv2.getPerspectiveTransform(
            page.corners.astype(np.float32), corners_f.astype(np.float32)
        )
        cv2.warpPerspective(
            page.image, warp, FRAME[::-1], dst=frame, borderMode=cv2.BORDER_TRANSPARENT
        )
        if shot.hand:
            x = round(1010 - 300 * np.sin(np.pi * t))
            cv2.circle(hand, (x, 450), 80, 1, cv2.FILLED)
            cv2.line(hand, (x, 450), (1400, 570), 1, 120)
            frame[hand > 0] = (120, 150, 205)
    frame = np.clip(frame + rng.normal(0, noise, (*FRAME, 1)), 0, 255).astype(np.uint8)
    return frame, truth, hand > 0


def word_errors(controller, step, page: Page, truth: np.ndarray) -> list[float]:
    """Largest distance of each drawn word from its true letters in the frame, in pixels."""
    solution = controller.renderer.solution
    expected = {r.word: r.hits for r in solve(page.letters, controller.words)}

    def points(path, homography, cell_px):
        centers = np.array([[cell_center(r, c, cell_px) for r, c in path]], np.float64)
        return cv2.perspectiveTransform(centers, homography)[0]

    errors = []
    for result in solution.results:
        targets = [points(hit.path, truth, P) for hit in expected[result.word]]
        for hit in result.hits:
            drawn = points(hit.path, step.h_g2f, solution.cell_px)
            drawn = drawn if step.sheet is None else step.sheet.bend(drawn)
            errors.append(
                min(
                    (
                        float(np.linalg.norm(drawn - t[::d], axis=1).max())
                        for t in targets
                        for d in (1, -1)
                    ),
                    default=float("inf"),
                )
            )
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--words", type=Path, default=Path("data/words.txt"))
    parser.add_argument("--noise", type=float, default=5.0, help="gray levels")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--save", type=Path, help="folder for one frame per second")
    parser.add_argument("--output", type=Path, default=Path("results/t5/app_benchmark.json"))
    parser.add_argument("--opencv-threads", type=int, default=1)
    args = parser.parse_args()
    if args.opencv_threads < 1:
        parser.error("Expected positive --opencv-threads")
    cv2.setNumThreads(args.opencv_threads)
    words = load_words(args.words)
    cases = json.loads(Path("tests/fixtures/t3_annotations.json").read_text(encoding="utf-8"))
    first, second = (load_page(case) for case in cases)
    unseen = generated_page(words, 16, args.seed)
    shots = [
        Shot("still", 3, first),
        Shot(
            "tilt_and_zoom",
            4,
            first,
            lambda t: (0, 40 * np.sin(2 * np.pi * t), 1 - 0.3 * np.sin(np.pi * t)),
        ),
        Shot("rotate", 3, first, lambda t: (180 * t, 0, 1)),
        Shot("still_again", 3.5, first, lambda t: (180, 0, 1)),
        Shot("hand", 2, first, lambda t: (180, 0, 1), hand=True),
        Shot("empty_table", 1, None),
        Shot("second_page", 5, second, lambda t: (180, 20, 1)),
        Shot("unseen_16x16", 7, unseen, lambda t: (-35, 15, 1)),
    ]
    rng = np.random.default_rng(args.seed)
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    report, times, detections, index = {}, [], 0, 0
    with ThreadPoolExecutor(1) as executor:
        controller = build_controller(words, executor)
        for shot in shots:
            errors, painted, states = [], [], []
            begin, first_drawn, drawn, wrong_page = index, None, 0, 0
            for i in range(round(shot.seconds * FPS)):
                start = perf_counter()
                frame, truth, hand = photograph(shot, i / (shot.seconds * FPS), args.noise, rng)
                step = controller.step(FramePacket(index, index / FPS, frame), FPS)
                m = step.metrics
                times.append(m.prepare_ms + m.track_ms + (m.search_ms or 0) + m.render_ms)
                detections += m.detection_ran
                if not states or states[-1] != m.state:
                    states.append(m.state)
                if m.overlay == "drawn":
                    drawn += 1
                    first_drawn = i if first_drawn is None else first_drawn
                    if truth is None:
                        wrong_page += 1
                    else:
                        errors.append(word_errors(controller, step, shot.page, truth))
                    if hand.any():
                        changed = (step.image[60:] != frame[60:]).any(axis=2)
                        painted.append(float((changed & hand[60:]).sum() / hand[60:].sum()))
                if args.save and i % FPS == FPS - 1:
                    cv2.imwrite(str(args.save / f"{index:04d}_{shot.name}.png"), step.image)
                index += 1
                # Reading runs in real time, so frames must not arrive faster than a camera.
                sleep(max(0.0, 1 / FPS - (perf_counter() - start)))
            flat = [e for frame_errors in errors for e in frame_errors]
            solution = controller.renderer.solution
            report[shot.name] = {
                "frames": index - begin,
                "drawn": drawn,
                "first_drawn_s": None if first_drawn is None else round(first_drawn / FPS, 2),
                "drawn_without_page": wrong_page,
                "words": {r.word: r.status for r in solution.results} if drawn else None,
                "word_error_px": {
                    "median": round(float(np.median(flat)), 2),
                    "max": round(float(np.max(flat)), 2),
                }
                if flat
                else None,
                "hand_painted_max_pct": round(100 * max(painted), 3) if painted else None,
                "states": " ".join(states[:12]),
            }
    q = np.percentile(times, (50, 95, 100)).round(1).tolist()
    report["overall"] = {
        "frames": index,
        "frame_ms": dict(zip(("median", "p95", "max"), q)),
        "median_processing_fps": round(1000 / q[0], 1),
        "detection_pct": round(100 * detections / index, 2),
        "searches": controller.searches,
    }
    text = json.dumps(report, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
