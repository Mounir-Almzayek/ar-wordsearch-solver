"""Calibrate on the supplied reference images and replay generated, annotated video."""

import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ar_wordsearch.tracking.clarity import ClarityConfig, ClearGridGate, measure_cells
from ar_wordsearch.tracking.config import StabilityConfig, TrackingConfig
from ar_wordsearch.tracking.optical_flow import OpticalFlowTracker
from ar_wordsearch.tracking.pose import project_points

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/tracking/reference_validation"
# Human annotations in an 800-pixel-wide preview of the instructor images.
REFERENCES = (
    ("example_1.png", 10, [[61, 157], [739, 157], [739, 836], [61, 836]], "calibration"),
    ("example_2.jpg", 12, [[279, 85], [558, 126], [525, 424], [224, 376]], "holdout"),
)
SIZE = (1280, 720)


def load_reference(name: str, cells: int, points: list) -> np.ndarray:
    image = cv2.imread(str(ROOT / "data/examples" / name), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Missing reference: {name}")
    corners = np.asarray(points, np.float32) * (image.shape[1] / 800)
    side = cells * 40
    target = np.array([[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]], np.float32)
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, target), (side, side))


def variants(grid: np.ndarray):
    yield "clean", grid, True
    yield "dim", (grid.astype(np.float32) * 0.55 + 12).astype(np.uint8), True
    shadow = grid.copy()
    shadow[:, : grid.shape[1] // 2] = (
        shadow[:, : grid.shape[1] // 2].astype(np.float32) * 0.55 + 12
    ).astype(np.uint8)
    yield "half_shadow", shadow, True
    yield "blur", cv2.GaussianBlur(grid, (15, 15), 4), False
    covered = grid.copy()
    covered[: grid.shape[0] // 4] = 130
    yield "quarter_cover", covered, False
    yield "blank", np.full_like(grid, 220), False


def calibration(grid: np.ndarray, cells: int, name: str, split: str) -> list[dict]:
    records = []
    cfg = ClarityConfig()
    for condition, image, expected in variants(grid):
        plausible, contrast, ink = measure_cells(image, (cells, cells), cfg)
        sharpness = float(cv2.Laplacian(image, cv2.CV_64F).var())
        gate = ClearGridGate(cfg)
        side = image.shape[0] - 1
        corners = np.array([[0, 0], [side, 0], [side, side], [0, side]], np.float32)
        for _ in range(cfg.stable_observations):
            observation = gate.update(
                image,
                (cells, cells),
                corners,
                image.shape,
                stable=sharpness >= StabilityConfig().min_laplacian_variance,
            )
        predicted = observation.ready
        records.append(
            {
                "reference": name,
                "split": split,
                "condition": condition,
                "expected_clear": expected,
                "predicted_clear": predicted,
                "plausible_cells": int(plausible.sum()),
                "total_cells": cells**2,
                "min_contrast": float(contrast.min()),
                "min_ink": float(ink.min()),
                "max_ink": float(ink.max()),
                "canonical_laplacian_variance": sharpness,
            }
        )
    return records


def corners_at(angle: float, side: int) -> tuple[np.ndarray, np.ndarray]:
    end = side - 1
    source = np.array([[0, 0], [end, 0], [end, end], [0, end]], np.float32)
    matrix = cv2.getRotationMatrix2D((end / 2, end / 2), angle, 360 / side)
    matrix[:, 2] += np.array(SIZE) / 2 - end / 2
    homography = np.vstack((matrix, [0, 0, 1]))
    return homography, project_points(homography, source)


def write_video(grid: np.ndarray, path: Path) -> list:
    # Encoded video based on a supplied image; NOT camera footage.
    angles = [0.0] * 5 + list(np.linspace(0, 360, 121)[1:])
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, SIZE)
    if not writer.isOpened():
        raise RuntimeError("MJPG video writer unavailable")
    truth = []
    try:
        for angle in angles:
            matrix, corners = corners_at(float(angle), grid.shape[0])
            frame = cv2.warpPerspective(grid, matrix, SIZE, borderValue=100)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
            truth.append((matrix, corners))
    finally:
        writer.release()
    return truth


def replay(path: Path, truth: list, *, keyframe: bool) -> dict:
    cap = cv2.VideoCapture(str(path))
    tracker = OpticalFlowTracker(TrackingConfig(use_keyframe=keyframe))
    errors = []
    invalid = 0
    timings = []
    count = 0
    try:
        for index, (matrix, corners) in enumerate(truth):
            ok, image = cap.read()
            if not ok:
                raise RuntimeError("Video truncated during replay")
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            start = perf_counter()
            pose = tracker.initialize(gray, matrix, corners) if index == 0 else tracker.update(gray)
            timings.append((perf_counter() - start) * 1000)
            count += 1
            if pose.valid and pose.corners_f is not None:
                error = float(np.sqrt(np.mean(np.sum((pose.corners_f - corners) ** 2, axis=1))))
                errors.append(error)
            else:
                invalid += 1
                # Oracle recovery only after loss; counted separately, never as tracked frames.
                tracker.initialize(gray, matrix, corners)
    finally:
        cap.release()
    return {
        "frames": count,
        "valid_pose_frames": count - invalid,
        "oracle_recoveries": invalid,
        "accurate_frames_le_5px": sum(x <= 5 for x in errors),
        "median_corner_rmse_px": float(np.median(errors)) if errors else None,
        "p95_corner_rmse_px": float(np.percentile(errors, 95)) if errors else None,
        "median_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
    }


def rotation_pairs(grid: np.ndarray, *, keyframe: bool) -> list[dict]:
    h0, c0 = corners_at(0, grid.shape[0])
    frame0 = cv2.warpPerspective(grid, h0, SIZE, borderValue=100)
    results = []
    for angle in (15, 30, 45, 90, 135, 180):
        tracker = OpticalFlowTracker(TrackingConfig(use_keyframe=keyframe))
        start = tracker.initialize(frame0, h0, c0)
        h, corners = corners_at(angle, grid.shape[0])
        frame = cv2.warpPerspective(grid, h, SIZE, borderValue=100)
        pose = tracker.update(frame) if start.valid else start
        error = None
        if pose.valid and pose.corners_f is not None:
            error = float(np.sqrt(np.mean(np.sum((pose.corners_f - corners) ** 2, axis=1))))
        results.append(
            {"angle": angle, "valid": pose.valid, "rmse_px": error, "reason": pose.reason}
        )
    return results


def main() -> None:
    cv2.setNumThreads(1)
    cv2.setRNGSeed(7)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    calibration_rows = []
    results = []
    for name, cells, corners, split in REFERENCES:
        grid = load_reference(name, cells, corners)
        calibration_rows.extend(calibration(grid, cells, name, split))
        video = OUTPUT / f"{Path(name).stem}_generated.avi"
        truth = write_video(grid, video)
        annotations = {
            "grid_shape": [cells, cells],
            "cell_px": 40,
            "source_kind": "generated_from_reference_image",
            "frames": [
                {"frame_id": index, "corners": corners_f.tolist()}
                for index, (_, corners_f) in enumerate(truth)
            ],
        }
        video.with_suffix(".json").write_text(json.dumps(annotations), encoding="utf-8")
        results.append(
            {
                "reference": name,
                "lk_only": replay(video, truth, keyframe=False),
                "hybrid": replay(video, truth, keyframe=True),
                "lk_rotation_pairs": rotation_pairs(grid, keyframe=False),
                "hybrid_rotation_pairs": rotation_pairs(grid, keyframe=True),
            }
        )
    with (OUTPUT / "calibration.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(calibration_rows[0]))
        writer.writeheader()
        writer.writerows(calibration_rows)
    summary = {
        "scope": "instructor images; generated video/transforms, not physical camera",
        "opencv": cv2.__version__,
        "calibration": calibration_rows,
        "rotation": results,
    }
    rendered = json.dumps(summary, indent=2)
    (OUTPUT / "reference_summary.json").write_text(rendered + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "calibration_correct": sum(
                    r["expected_clear"] == r["predicted_clear"] for r in calibration_rows
                ),
                "total": len(calibration_rows),
                "rotation": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
