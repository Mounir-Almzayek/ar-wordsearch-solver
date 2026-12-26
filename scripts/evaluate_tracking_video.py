"""Annotate or evaluate a real recorded video with independent corner ground truth."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ar_wordsearch.tracking.optical_flow import OpticalFlowTracker

WINDOW = "T4 ground-truth annotation"


def annotate(source: Path, output: Path, rows: int, cols: int, every: int) -> None:
    """Click physical grid corners in a persistent text orientation, or mark absent."""
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Cannot open recorded video")
    labels = []
    clicks = []

    def click(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((x, y))

    try:
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, click)
        index = 0
        stop = False
        while not stop:
            ok, frame = cap.read()
            if not ok:
                break
            if index % every == 0:
                clicks.clear()
                while True:
                    view = frame.copy()
                    for number, point in enumerate(clicks, 1):
                        cv2.circle(view, point, 4, (0, 255, 255), -1)
                        cv2.putText(
                            view,
                            str(number),
                            point,
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 255),
                            1,
                        )
                    cv2.imshow(WINDOW, view)
                    key = cv2.waitKey(20) & 0xFF
                    if key == ord("r"):
                        clicks.clear()
                    elif key == ord("n"):
                        labels.append({"frame_id": index, "corners": None})
                        break
                    elif key in (10, 13) and len(clicks) == 4:
                        labels.append({"frame_id": index, "corners": list(clicks)})
                        break
                    elif key == ord("q"):
                        stop = True
                        break
            index += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
    if not labels:
        raise ValueError("No annotations recorded")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"grid_shape": [rows, cols], "cell_px": 40, "frames": labels}
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def evaluate(
    source: Path, annotations: Path, output: Path, *, oracle_reinitialize: bool = False
) -> dict:
    """Report actual tracked poses; initialization and oracle recovery are excluded."""
    data = json.loads(annotations.read_text(encoding="utf-8"))
    rows, cols = data["grid_shape"]
    cell_px = data["cell_px"]
    if not (8 <= rows <= 16 and 8 <= cols <= 16 and 8 <= cell_px <= 128):
        raise ValueError("Invalid annotation grid")
    labels = {item["frame_id"]: item["corners"] for item in data["frames"]}
    if not labels or min(labels) < 0 or len(labels) != len(data["frames"]):
        raise ValueError("Invalid or duplicate frame labels")
    width, height = cols * cell_px, rows * cell_px
    canonical = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        np.float32,
    )
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Cannot open recorded video")
    tracker = OpticalFlowTracker()
    initialized = False
    records = []
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            truth = labels.get(index)
            start = perf_counter()
            oracle = False
            pose = tracker.update(gray) if initialized else None
            if truth is not None:
                truth = np.asarray(truth, np.float32)
                if truth.shape != (4, 2) or not np.isfinite(truth).all():
                    raise ValueError(f"Invalid corners at frame {index}")
                if not initialized or (oracle_reinitialize and not pose.valid):
                    h = cv2.getPerspectiveTransform(canonical, truth)
                    pose = tracker.initialize(gray, h, truth)
                    initialized = True
                    oracle = True
            elapsed = (perf_counter() - start) * 1000
            valid = pose is not None and pose.valid
            error = None
            if truth is not None and valid and not oracle:
                error = float(np.sqrt(np.mean(np.sum((pose.corners_f - truth) ** 2, axis=1))))
            records.append(
                {
                    "frame_id": index,
                    "annotated": index in labels,
                    "present": truth is not None if index in labels else None,
                    "oracle_initialization": oracle,
                    "pose_valid": valid,
                    "corner_rmse_px": error,
                    "duration_ms": elapsed,
                    "reason": pose.reason if pose is not None else "waiting_for_initialization",
                }
            )
            index += 1
    finally:
        cap.release()
    if not records or max(labels) >= len(records):
        raise ValueError("Missing video frames or annotations exceed video")
    scored = [r for r in records if r["present"] and not r["oracle_initialization"]]
    errors = [r["corner_rmse_px"] for r in scored if r["corner_rmse_px"] is not None]
    absent = [r for r in records if r["present"] is False]
    durations = [r["duration_ms"] for r in records if not r["oracle_initialization"]]
    summary = {
        "source": source.name,
        "source_kind": data.get("source_kind", "user_supplied_recording_unverified_origin"),
        "frames": len(records),
        "annotated_present_scored": len(scored),
        "accurate_present_le_5px": sum(error <= 5 for error in errors),
        "missed_present": sum(not r["pose_valid"] for r in scored),
        "false_valid_absent": sum(r["pose_valid"] for r in absent),
        "annotated_absent": len(absent),
        "oracle_initializations": sum(r["oracle_initialization"] for r in records),
        "median_corner_rmse_px": float(np.median(errors)) if errors else None,
        "p95_corner_rmse_px": float(np.percentile(errors, 95)) if errors else None,
        "median_tracking_ms": float(np.median(durations)) if durations else None,
        "p95_tracking_ms": float(np.percentile(durations, 95)) if durations else None,
        "opencv": cv2.__version__,
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "video_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (output / "video_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--annotate", action="store_true")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--cols", type=int, default=10)
    parser.add_argument("--every", type=int, default=15)
    parser.add_argument("--oracle-reinitialize", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/tracking/video_eval"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.annotate:
        if not 8 <= args.rows <= 16 or not 8 <= args.cols <= 16 or args.every < 1:
            parser.error("Invalid annotation parameters")
        print("Click original TL, TR, BR, BL; Enter saves; N absent; R retry; Q finish.")
        annotate(args.source, args.annotations, args.rows, args.cols, args.every)
    else:
        result = evaluate(
            args.source, args.annotations, args.output, oracle_reinitialize=args.oracle_reinitialize
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
