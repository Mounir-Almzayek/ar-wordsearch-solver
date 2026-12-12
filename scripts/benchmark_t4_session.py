"""Measure a complete T4 session with controlled oracle inputs, not the full app."""

import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.pipeline.t4_session import Detection, Reading, TrackingSession
from scripts.benchmark_tracking import CELLS, GRID_SIDE, HEIGHT, SEED, WIDTH, make_grid, true_pose

FRAME_COUNT = 240
ABSENT_START, SWAP_FRAME = 80, 90
OCCLUSION_START, OCCLUSION_END = 130, 170
SHADOW_START, SHADOW_END = 180, 200
OUTPUT = Path("results/tracking")


def _letters(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([chr(int(rng.integers(65, 91))) for _ in range(CELLS**2)]).reshape(
        CELLS, CELLS
    )


def run() -> tuple[list[dict], dict]:
    """The detector and recognition are deliberately controlled test doubles."""
    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    current_frame = 0
    h, corners = true_pose(0, FRAME_COUNT, "static")
    grids = (make_grid(SEED), make_grid(SEED + 1))
    matrices = (_letters(SEED), _letters(SEED + 1))
    shape = (CELLS, CELLS)

    def detect(_frame):
        if ABSENT_START <= current_frame < SWAP_FRAME:
            return None
        return Detection(h, corners, shape, GRID_SIDE // CELLS)

    def read(_grid):
        index = int(current_frame >= SWAP_FRAME)
        return Reading(matrices[index], np.full(shape, 0.95), np.ones(shape, bool))

    session = TrackingSession(detect, read)
    records = []
    first_version = None
    for current_frame in range(FRAME_COUNT):
        absent = ABSENT_START <= current_frame < SWAP_FRAME
        occluded = OCCLUSION_START <= current_frame < OCCLUSION_END
        shadow = SHADOW_START <= current_frame < SHADOW_END
        grid = grids[int(current_frame >= SWAP_FRAME)].copy()
        if occluded:
            grid[:, : GRID_SIDE // 4] = 125
        if shadow:
            grid[:, : GRID_SIDE // 2] = (
                grid[:, : GRID_SIDE // 2].astype(np.float32) * 0.55 + 12
            ).astype(np.uint8)
        frame = np.full((HEIGHT, WIDTH), 100, np.uint8)
        if not absent:
            frame = cv2.warpPerspective(grid, h, (WIDTH, HEIGHT), borderValue=100)
        result = session.step(frame, current_frame, verified_clear=not (absent or occluded))
        if first_version is None and result.matrix_to_search is not None:
            first_version = result.version
        stale = (
            current_frame >= ABSENT_START
            and result.overlay_allowed
            and result.version == first_version
        )
        phase = "paper_b" if current_frame >= SWAP_FRAME else "paper_a"
        if absent:
            phase = "absent"
        elif occluded:
            phase = "occluded"
        elif shadow:
            phase = "shadow"
        records.append(
            {
                "frame_id": current_frame,
                "phase": phase,
                "state": result.state.value,
                "pose_valid": result.pose.valid,
                "identity": result.identity.value,
                "detect": result.detection_ran,
                "read": result.reading_ran,
                "search": result.matrix_to_search is not None,
                "overlay_eligible": result.overlay_allowed,
                "stale_overlay_eligible": stale,
                "puzzle_id": result.version.puzzle_id if result.version else None,
                "revision": result.version.revision if result.version else None,
                "mask_coverage": result.mask.coverage if result.mask else None,
                "duration_ms": result.duration_ms,
            }
        )
    events = [r["frame_id"] for r in records if r["search"]]
    recovery = next(
        (r["frame_id"] - SWAP_FRAME for r in records[SWAP_FRAME:] if r["overlay_eligible"]),
        None,
    )
    durations = [r["duration_ms"] for r in records]
    summary = {
        "scope": "720p complete T4 decisions; oracle T2/T3 and clear flag; no real search or AR",
        "frames": FRAME_COUNT,
        "frame_size": [WIDTH, HEIGHT],
        "search_events": events,
        "stale_overlay_eligible_frames": sum(r["stale_overlay_eligible"] for r in records),
        "recovery_after_swap_frames": recovery,
        "detection_calls": sum(r["detect"] for r in records),
        "reading_calls": sum(r["read"] for r in records),
        "median_t4_ms": float(np.median(durations)),
        "p95_t4_ms": float(np.percentile(durations, 95)),
        "states": dict(Counter(r["state"] for r in records)),
        "occluded_pose_valid_frames": sum(
            r["pose_valid"] for r in records[OCCLUSION_START:OCCLUSION_END]
        ),
        "occluded_overlay_eligible_frames": sum(
            r["overlay_eligible"] for r in records[OCCLUSION_START:OCCLUSION_END]
        ),
    }
    return records, summary


def main() -> None:
    records, summary = run()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "session.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    rendered = json.dumps(summary, indent=2)
    (OUTPUT / "session_summary.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
