"""Controlled T5 measurements on generated scenes with known truth. Not camera evidence."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ar_wordsearch.ar.canvas import Overlay, cell_center, draw_overlay
from ar_wordsearch.ar.projection import (
    PoseSmoother,
    SmootherConfig,
    composite,
    corner_errors,
    pose_from_corners,
)
from ar_wordsearch.ar.renderer import ArRenderer
from ar_wordsearch.search.solver import load_words
from scripts.t5.t5_demo import FRAME, Scene, camera_corners

FPS = 30


def stats(values) -> dict[str, float]:
    return {
        "median": round(float(np.median(values)), 3),
        "p95": round(float(np.percentile(values, 95)), 3),
        "max": round(float(np.max(values)), 3),
    }


def placement(scene: Scene) -> dict[str, dict[str, float]]:
    """Pixel centroid of a rendered dot against the direct projection of its cell center."""
    p, (rows, cols) = scene.cell_px, scene.shape
    black = np.zeros((*FRAME, 3), np.uint8)
    report = {}
    for tilt in (0, 30, 45, 60):
        errors = []
        for angle in range(0, 360, 15):
            h = pose_from_corners(
                camera_corners(scene.shape, p, angle, tilt, 36, (640, 360)), scene.shape, p
            )
            for row, col in ((0, 0), (0, cols - 1), (rows - 1, 0), (rows // 2, cols // 2)):
                x, y = cell_center(row, col, p)
                layer = np.zeros((rows * p, cols * p, 4), np.uint8)
                spot = round(x * 16), round(y * 16)
                cv2.circle(layer, spot, 6 * 16, (255,) * 4, cv2.FILLED, cv2.LINE_AA, 4)
                ink = composite(black, Overlay(layer, scene.shape, p), h)[..., 0].astype(float)
                ys, xs = np.nonzero(ink)
                w = ink[ys, xs]
                u, v, k = h @ (x, y, 1)
                errors.append(
                    np.hypot((xs * w).sum() / w.sum() - u / k, (ys * w).sum() / w.sum() - v / k)
                )
        report[f"tilt_{tilt}"] = stats(errors)
    return report


def smoothing(scene: Scene, noise: float, seed: int) -> dict[str, dict]:
    """Jitter and corner error of noisy poses for three filters and three page speeds."""
    filters = {
        "none": SmootherConfig(max_lag_px=0),
        "fixed_1hz": SmootherConfig(gain=0, max_lag_px=1e9),
        "one_euro": SmootherConfig(),
    }
    page = camera_corners(scene.shape, scene.cell_px, 15, 25, 40)
    time = np.arange(300) / FPS
    report = {}
    for name, amplitude in (("still", 0), ("slow", 50), ("fast", 250)):
        # Peak speed in px/s is amplitude * 2, moving along x.
        truth = page + (amplitude * np.sin(2 * time))[:, None, None] * (1.0, 0.0)
        noisy = truth + np.random.default_rng(seed).normal(0, noise, truth.shape)
        report[name] = {"peak_speed_px_s": amplitude * 2}
        for label, config in filters.items():
            smoother = PoseSmoother(config)
            shown = [smoother.update(corners, t) for corners, t in zip(noisy, time)]
            errors = [
                corner_errors(
                    pose_from_corners(c, scene.shape, scene.cell_px), t, scene.shape, scene.cell_px
                )
                for c, t in zip(shown, truth)
            ]
            shake = np.diff(np.array(shown) - truth, axis=0)[FPS:]
            report[name][label] = {
                "jitter_rms_px": round(float(np.sqrt((shake**2).sum(axis=2).mean())), 3),
                "corner_error_px": stats(np.concatenate(errors[FPS:])),
            }
    return report


def leakage(scene: Scene, frames: int) -> dict[str, float]:
    """Share of the hand painted by strokes, and visible stroke area lost to whole-cell masking."""
    solution = scene.solution()
    overlay = draw_overlay(solution.results, solution.shape, solution.cell_px)
    hand_px = without = with_mask = lost = visible = 0
    for time in np.linspace(0, 10, frames):  # the hand crosses the page several times
        h = pose_from_corners(scene.corners(time), scene.shape, scene.cell_px)
        hand = scene.hand(time)
        frame = np.full((*FRAME, 3), 255, np.uint8)
        plain = (composite(frame, overlay, h) != 255).any(axis=2)
        masked = composite(frame, overlay, h, scene.occlusion(hand, h).mask_g)
        masked = (masked != 255).any(axis=2)
        hand_px += hand.sum()
        without += (plain & hand).sum()
        with_mask += (masked & hand).sum()
        visible += (plain & ~hand).sum()
        lost += (plain & ~masked & ~hand).sum()
    return {
        "frames": frames,
        "hand_painted_without_mask_pct": round(100 * float(without / hand_px), 3),
        "hand_painted_with_mask_pct": round(100 * float(with_mask / hand_px), 3),
        "leak_removed_pct": round(100 * float(1 - with_mask / without), 2),
        "visible_stroke_hidden_pct": round(100 * float(lost / visible), 2),
    }


def timing(words, frames: int, seed: int) -> dict[str, dict]:
    """Full render call at 1280x720 including masking, projection, mirroring and the bar."""
    report = {}
    for size in (8, 12, 16):
        scene = Scene(words, (size, size), seed=seed)
        solution = scene.solution()
        renderer = ArRenderer(mirror=True)
        start = perf_counter()
        renderer.set_solution(solution)
        redraw = (perf_counter() - start) * 1000
        times = []
        for i in range(frames):
            time = i / FPS
            corners = scene.corners(time)
            pose = pose_from_corners(corners, scene.shape, scene.cell_px)
            frame = scene.photograph(corners)
            mask = scene.occlusion(scene.hand(time), pose)
            start = perf_counter()
            shown = renderer.render(
                frame,
                time,
                h_g2f=pose,
                token=1,
                occlusion=mask,
                state="TRACK",
                fps=30.0,
                words=scene.words,
            )
            times.append((perf_counter() - start) * 1000)
            if not shown.drawn:
                raise RuntimeError(f"Overlay hidden: {shown.reason}")
        report[f"{size}x{size}"] = {"render_ms": stats(times), "layer_redraw_ms": round(redraw, 1)}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--words", type=Path, default=Path("data/words.txt"))
    parser.add_argument("--noise", type=float, default=0.7)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/t5/benchmark.json"))
    args = parser.parse_args()
    if args.frames < 1 or args.noise < 0:
        parser.error("Expected frames >= 1 and noise >= 0")
    words = load_words(args.words)
    scene = Scene(words, seed=args.seed)
    report = {
        "environment": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "machine": platform.machine(),
            "threads": cv2.getNumThreads(),
        },
        "seed": args.seed,
        "corner_noise_px": args.noise,
        "placement_error_px": placement(scene),
        "smoothing": smoothing(scene, args.noise, args.seed),
        "occlusion": leakage(scene, args.frames),
        "timing_720p": timing(words, args.frames, args.seed),
    }
    text = json.dumps(report, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
