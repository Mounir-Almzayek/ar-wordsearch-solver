"""Manual four-corner T4 lab for a webcam or recorded video; no OCR or detector."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ar_wordsearch.tracking.clarity import ClearGridGate
from ar_wordsearch.tracking.occlusion import estimate_occlusion
from ar_wordsearch.tracking.optical_flow import OpticalFlowTracker
from ar_wordsearch.tracking.stability import StabilityGate

WINDOW = "T4 tracking lab"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--cols", type=int, default=10)
    parser.add_argument("--cell-px", type=int, default=40)
    parser.add_argument("--output", type=Path, default=Path("results/tracking/lab.csv"))
    args = parser.parse_args()
    if not (8 <= args.rows <= 16 and 8 <= args.cols <= 16 and 8 <= args.cell_px <= 128):
        parser.error("Rows/cols must be 8–16; cell-px must be 8–128")
    source = int(args.source) if args.source.isdecimal() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise SystemExit("Cannot open source")
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    width, height = args.cols * args.cell_px, args.rows * args.cell_px
    canonical = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        np.float32,
    )
    clicks = []
    tracker = OpticalFlowTracker()
    gate = StabilityGate()
    clarity_gate = ClearGridGate()
    reference = None
    selecting = True
    frame_id = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def click(event, x, y, _flags, _param):
        if selecting and event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((x, y))

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, click)
    try:
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "frame_id",
                    "pose_valid",
                    "reason",
                    "inliers",
                    "inlier_ratio",
                    "fit_residual_px",
                    "stable",
                    "sharpness",
                    "mask_valid",
                    "mask_coverage",
                    "clarity_ready",
                    "min_projected_cell_px",
                    "t4_ms",
                ]
            )
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                # Freeze this exact frame while selecting; camera motion cannot move the clicks.
                if selecting:
                    canvas = frame.copy()
                    while selecting:
                        display = canvas.copy()
                        for point in clicks:
                            cv2.circle(display, point, 5, (0, 255, 255), -1)
                        cv2.putText(
                            display,
                            "Click TL TR BR BL | Enter: lock | R: retry | Q: quit",
                            (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 255, 255),
                            1,
                        )
                        cv2.imshow(WINDOW, display)
                        key = cv2.waitKey(20) & 0xFF
                        if key == ord("q"):
                            return
                        if key == ord("r"):
                            clicks.clear()
                            break
                        if key in (10, 13) and len(clicks) == 4:
                            corners = np.asarray(clicks, np.float32)
                            matrix = cv2.getPerspectiveTransform(canonical, corners)
                            pose = tracker.initialize(gray, matrix, corners)
                            if pose.valid:
                                selecting = False
                                gate.reset()
                                clarity_gate.reset()
                                reference = None
                            else:
                                print("Rejected selection:", pose.reason)
                                clicks.clear()
                    continue
                start = perf_counter()
                pose = tracker.update(gray)
                grid = None
                mask = None
                clarity = None
                roi = gray
                if pose.valid and pose.corners_f is not None:
                    x, y, w, h = cv2.boundingRect(pose.corners_f)
                    roi = gray[
                        max(0, y) : min(gray.shape[0], y + h), max(0, x) : min(gray.shape[1], x + w)
                    ]
                quality = gate.update(roi, pose.corners_f)
                if pose.valid:
                    grid = cv2.warpPerspective(gray, np.linalg.inv(pose.h_g2f), (width, height))
                    clarity = clarity_gate.update(
                        grid,
                        (args.rows, args.cols),
                        pose.corners_f,
                        gray.shape,
                        stable=quality.stable,
                    )
                    if reference is None and clarity.ready:
                        reference = grid.copy()
                    if reference is not None:
                        mask = estimate_occlusion(reference, grid, (args.rows, args.cols))
                else:
                    clarity_gate.reset()
                elapsed = (perf_counter() - start) * 1000
                writer.writerow(
                    [
                        frame_id,
                        pose.valid,
                        pose.reason,
                        pose.inlier_count,
                        pose.inlier_ratio,
                        pose.reprojection_error_px,
                        quality.stable,
                        quality.sharpness,
                        mask.valid if mask else None,
                        mask.coverage if mask else None,
                        clarity.ready if clarity else False,
                        clarity.min_cell_px if clarity else None,
                        elapsed,
                    ]
                )
                frame_id += 1
                if pose.valid:
                    cv2.polylines(
                        frame, [np.rint(pose.corners_f).astype(np.int32)], True, (0, 255, 0), 2
                    )
                    if mask is not None and mask.valid:
                        projected = cv2.warpPerspective(
                            mask.mask_g.astype(np.uint8),
                            pose.h_g2f,
                            (frame.shape[1], frame.shape[0]),
                            flags=cv2.INTER_NEAREST,
                        ).astype(bool)
                        frame[projected] = (
                            0.5 * frame[projected] + np.array([0, 0, 127.5])
                        ).astype(np.uint8)
                label = "TRACK" if pose.valid else "LOST"
                cv2.putText(
                    frame,
                    f"{label} | {elapsed:.1f} ms | R: select Q: quit",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    1,
                )
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    clicks.clear()
                    selecting = True
                    tracker.reset()
                    gate.reset()
                    clarity_gate.reset()
                    reference = None
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
