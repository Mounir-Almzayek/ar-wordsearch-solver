"""Reproducible T4-only synthetic benchmark; no webcam, OCR or real detector."""

import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ar_wordsearch.pipeline.state import StateInput
from ar_wordsearch.pipeline.tracking_policy import TrackingPolicy
from ar_wordsearch.tracking.models import PoseEstimate
from ar_wordsearch.tracking.occlusion import estimate_occlusion
from ar_wordsearch.tracking.optical_flow import OpticalFlowTracker

WIDTH, HEIGHT = 1280, 720
GRID_SIDE, CELLS = 440, 11
SEED = 7
SCENARIOS = ("static", "motion", "occlusion")


def make_grid(seed: int = SEED) -> np.ndarray:
    """Generate an independent textured letter grid, not a supplied solution."""
    rng = np.random.default_rng(seed)
    grid = np.full((GRID_SIDE, GRID_SIDE), 232, np.uint8)
    cell = GRID_SIDE // CELLS
    for row in range(CELLS):
        for col in range(CELLS):
            letter = chr(int(rng.integers(65, 91)))
            cv2.putText(
                grid,
                letter,
                (col * cell + 7, row * cell + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                25,
                2,
                cv2.LINE_AA,
            )
    cv2.rectangle(grid, (0, 0), (GRID_SIDE - 1, GRID_SIDE - 1), 25, 3)
    return grid


def true_pose(index: int, total: int, scenario: str) -> tuple[np.ndarray, np.ndarray]:
    """Known projective transform for independent geometric error measurement."""
    end = GRID_SIDE - 1
    source = np.array([[0, 0], [end, 0], [end, end], [0, end]], np.float32)
    phase = 2 * np.pi * index / total
    angle = phase if scenario == "motion" else 0.0
    scale = 0.85 + 0.08 * np.sin(phase) if scenario == "motion" else 0.85
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    corners = (source - end / 2) @ rotation.T * scale
    if scenario == "motion":
        corners[0] += [15 * np.sin(phase), 12 * np.cos(phase)]
        corners[2] += [-12 * np.sin(phase), 10 * np.cos(phase)]
        corners += [25 * np.sin(phase), 10 * np.cos(phase)]
    corners = (corners + [WIDTH / 2, HEIGHT / 2]).astype(np.float32)
    return cv2.getPerspectiveTransform(source, corners), corners


def make_frame(
    reference: np.ndarray, index: int, total: int, scenario: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    matrix, corners = true_pose(index, total, scenario)
    truth_mask = np.zeros_like(reference, dtype=bool)
    grid = reference
    if scenario == "occlusion" and total // 4 <= index < 3 * total // 4:
        grid = reference.copy()
        truth_mask[:, : GRID_SIDE // 4] = True
        grid[truth_mask] = 125
    frame = cv2.warpPerspective(grid, matrix, (WIDTH, HEIGHT), borderValue=100)
    return frame, matrix, corners, truth_mask


def _iou(mask: np.ndarray, truth: np.ndarray) -> float | None:
    union = int((mask | truth).sum())
    return float((mask & truth).sum() / union) if union else None


def run_scenario(scenario: str, frames: int) -> list[dict]:
    """Measure T4 only; an oracle supplies geometry when policy requests detection."""
    if scenario not in SCENARIOS or frames < 20:
        raise ValueError("Invalid benchmark scenario or frame count")
    reference = make_grid()
    policy = TrackingPolicy()
    tracker = OpticalFlowTracker()
    records = []
    for frame_id in range(frames):
        frame, truth_h, truth_corners, truth_mask = make_frame(
            reference, frame_id, frames, scenario
        )
        start = perf_counter()
        request = policy.request(frame_id, needs_refresh=tracker.needs_refresh)
        if request.detect:
            policy.record_detection(frame_id)
            pose = tracker.initialize(frame, truth_h, truth_corners)
        elif request.track:
            pose = tracker.update(frame)
        else:
            pose = PoseEstimate.failure("waiting_for_detection")
        mask_iou = None
        mask_valid = None
        if scenario == "occlusion" and pose.valid and pose.h_g2f is not None:
            canonical = cv2.warpPerspective(
                frame, np.linalg.inv(pose.h_g2f), (GRID_SIDE, GRID_SIDE)
            )
            mask = estimate_occlusion(reference, canonical, (CELLS, CELLS))
            mask_valid = mask.valid
            if truth_mask.any():
                mask_iou = _iou(mask.mask_g, truth_mask)
        # Mock reader-ready signal: this benchmark does not measure recognition.
        policy.observe(
            StateInput(
                pose_valid=pose.valid,
                detection_valid=request.detect and pose.valid,
                stable=True,
                matrix_ready=True,
            )
        )
        elapsed_ms = (perf_counter() - start) * 1000
        error = None
        if pose.valid and pose.corners_f is not None:
            error = float(np.sqrt(np.mean(np.sum((pose.corners_f - truth_corners) ** 2, axis=1))))
        records.append(
            {
                "frame_id": frame_id,
                "scenario": scenario,
                "oracle_detection": request.detect,
                "pose_valid": pose.valid,
                "duration_ms": elapsed_ms,
                "corner_rmse_px": error,
                "inliers": pose.inlier_count,
                "mask_valid": mask_valid,
                "mask_iou": mask_iou,
                "reason": pose.reason,
            }
        )
    return records


def summarize(records: list[dict]) -> dict:
    times = [r["duration_ms"] for r in records]
    tracked = [r for r in records if not r["oracle_detection"]]
    errors = [r["corner_rmse_px"] for r in tracked if r["corner_rmse_px"] is not None]
    masks = [r["mask_iou"] for r in records if r["mask_iou"] is not None]
    median_ms = float(np.median(times))
    return {
        "scenario": records[0]["scenario"],
        "frames": len(records),
        "oracle_detection_ratio_pct": 100
        * sum(r["oracle_detection"] for r in records)
        / len(records),
        "valid_pose_ratio_pct": 100 * sum(r["pose_valid"] for r in records) / len(records),
        "median_t4_ms": median_ms,
        "p95_t4_ms": float(np.percentile(times, 95)),
        "median_t4_only_throughput_fps": 1000 / median_ms,
        "tracked_corner_rmse_median_px": float(np.median(errors)) if errors else None,
        "tracked_corner_rmse_p95_px": float(np.percentile(errors, 95)) if errors else None,
        "occlusion_mask_iou_median": float(np.median(masks)) if masks else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="all")
    parser.add_argument("--output", type=Path, default=Path("results/tracking"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    scenarios = SCENARIOS if args.scenario == "all" else (args.scenario,)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {
        "scope": "synthetic T4 only; oracle detection and mock recognition; not application FPS",
        "python": platform.python_version(),
        "machine": platform.machine(),
        "opencv": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "frame_size": [WIDTH, HEIGHT],
        "seed": SEED,
        "scenarios": [],
    }
    for scenario in scenarios:
        records = run_scenario(scenario, args.frames)
        with (args.output / f"{scenario}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        summary["scenarios"].append(summarize(records))
    rendered = json.dumps(summary, indent=2)
    (args.output / "summary.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
