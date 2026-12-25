"""Diagnostic T2/T3/T4 composition; run with the reviewed teammate sources available.

Uses the instructor's original files as inputs; annotations are evaluation only.
T1 video/word search and T5 rendering are not implemented by this script.
"""

import argparse
import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ar_wordsearch.pipeline.t4_adapters import (
    OrientationMemo,
    adapt_cell_readings,
    adapt_grid_geometry,
)
from ar_wordsearch.pipeline.t4_session import Reading, TrackingSession
from ar_wordsearch.tracking.config import SessionConfig

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Region:
    row: int
    col: int
    bounds_g: tuple[int, int, int, int]


def fit_frame(image: np.ndarray) -> np.ndarray:
    """Letterbox into a raw, unmirrored 1280x720 grayscale frame."""
    h, w = image.shape
    scale = min(720 / h, 1280 / w)
    resized = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    h, w = resized.shape
    frame = np.full((720, 1280), 180, np.uint8)
    y, x = (720 - h) // 2, (1280 - w) // 2
    frame[y : y + h, x : x + w] = resized
    return frame


def regions(grid: np.ndarray, p: int) -> list[Region]:
    return [
        Region(r, c, (c * p, r * p, (c + 1) * p, (r + 1) * p))
        for r in range(grid.shape[0] // p)
        for c in range(grid.shape[1] // p)
    ]


def reference_contains(truth: np.ndarray, word: str) -> bool:
    """Independent row/column/diagonal oracle, used only after processing."""
    lines = ["".join(row) for row in truth] + ["".join(col) for col in truth.T]
    for matrix in (truth, truth[::-1]):
        for offset in range(1 - matrix.shape[0], matrix.shape[1]):
            lines.append("".join(np.diagonal(matrix, offset=offset)))
    return any(word in line or word[::-1] in line for line in lines)


def evaluate(case: dict, args: argparse.Namespace, t2, reader, rank, search, words) -> dict:
    image = cv2.imread(str(ROOT / "data/examples" / case["image"]), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read {case['image']}")
    frame = fit_frame(np.rot90(image, args.turns).copy())
    detection_ms, reading_ms = [], []
    turns = 0
    orientation_memo = OrientationMemo()
    ranked_reads = 0

    def detect(raw: np.ndarray):
        start = perf_counter()
        small = cv2.resize(
            raw,
            (round(raw.shape[1] * args.scale), round(raw.shape[0] * args.scale)),
            interpolation=cv2.INTER_AREA,
        )
        _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        hit = t2.detect(small, binary, cell_size=args.cell_px)
        detection_ms.append(1000 * (perf_counter() - start))
        if hit is None:
            return None
        g = hit.grid
        return adapt_grid_geometry(g.H_g2f, (g.rows, g.cols), g.cell_px, small.shape, raw.shape)

    def read(grid: np.ndarray) -> Reading:
        nonlocal turns, ranked_reads
        start = perf_counter()
        shape = (grid.shape[0] // args.cell_px, grid.shape[1] // args.cell_px)
        cached = None if args.rank_every_read else orientation_memo.lookup(grid, shape)
        if cached is not None:
            turns = cached
            upright = np.rot90(grid, turns)
            readings = reader.read(upright, regions(upright, args.cell_px))
            reading_ms.append(1000 * (perf_counter() - start))
            return adapt_cell_readings(np.rot90(readings, -turns))
        cells = regions(grid, args.cell_px)
        ranked_reads += 1
        ranked = rank(
            reader,
            grid,
            cells,
            lambda evidence: sum(search(evidence, word).status == "EXACT" for word in set(words)),
        )
        reading_ms.append(1000 * (perf_counter() - start))
        best = ranked[0]
        if best.word_count <= ranked[1].word_count:
            shape = (grid.shape[0] // args.cell_px, grid.shape[1] // args.cell_px)
            return Reading(np.full(shape, ""), np.zeros(shape), np.zeros(shape, bool))
        turns = best.turns_ccw
        orientation_memo.remember(grid, shape, turns)
        # The solver searches all eight directions; use tracker G coordinates
        # without rotating H or the occlusion mask on every recognition probe.
        return adapt_cell_readings(np.rot90(best.readings, -turns))

    session = TrackingSession(
        detect,
        read,
        session=SessionConfig(
            min_reader_confidence=args.confidence_floor,
            min_current_agreement=1.0,
        ),
    )
    results = []
    accepted = []
    for frame_id in range(args.frames):
        result = session.step(frame, frame_id)
        results.append(result)
        if result.matrix_to_search is not None:
            accepted.append((result, turns))
    truth = np.array([list(row) for row in case["labels"]])
    hits = []
    correct = total = None
    if accepted:
        result, turns_at_commit = accepted[-1]
        upright = np.rot90(np.asarray(result.matrix_to_search), turns_at_commit)
        if upright.shape == truth.shape:
            correct, total = int((upright == truth).sum()), truth.size
        if result.search_evidence is not None:
            evidence = np.rot90(result.search_evidence, turns_at_commit)
            for word in words:
                found = search(evidence, word)
                paths_match = evidence.shape == truth.shape and all(
                    "".join(truth[r, c] for r, c in hit.path) == word for hit in found.hits
                )
                hits.append(
                    {
                        "word": word,
                        "status": found.status,
                        "paths_match_truth": bool(paths_match),
                        "presence_matches_truth": bool(found.hits)
                        == reference_contains(truth, word),
                    }
                )
    timings = [result.duration_ms for result in results]
    final = results[-1]
    return {
        "image": case["image"],
        "frame_shape": list(frame.shape),
        "input_turns_ccw": args.turns,
        "orientation_rank_calls": ranked_reads,
        "frames": len(results),
        "detections": len(detection_ms),
        "reads": len(reading_ms),
        "detection_ratio": len(detection_ms) / len(results),
        "searches": len(accepted),
        "first_search_frame": accepted[0][0].frame_id if accepted else None,
        "correct": correct,
        "total": total,
        "final_state": final.state.value,
        "overlay_eligible": final.overlay_allowed,
        "final_clarity": bool(final.clarity and final.clarity.ready),
        "min_projected_cell_px": final.clarity.min_cell_px if final.clarity else None,
        "median_ms": float(np.median(timings)),
        "serial_processing_fps": 1000 * len(timings) / sum(timings),
        "p95_ms": float(np.percentile(timings, 95)),
        "detection_median_ms": float(np.median(detection_ms)) if detection_ms else None,
        "reading_median_ms": float(np.median(reading_ms)) if reading_ms else None,
        "words": hits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=0.75)
    parser.add_argument("--cell-px", type=int, default=48)
    parser.add_argument("--confidence-floor", type=float, default=0.001)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--turns", type=int, choices=range(4), default=0)
    parser.add_argument("--rank-every-read", action="store_true")
    args = parser.parse_args()
    if not 0 < args.scale <= 1 or args.frames < 1:
        parser.error("Expected scale in (0,1] and positive frame count")
    # Current T2 uses sibling top-level imports; limit this workaround to the lab.
    sys.path.insert(0, str(ROOT / "scripts/t2"))
    t2 = importlib.import_module("t2_pipeline")
    recognition = importlib.import_module("ar_wordsearch.recognition.reader")
    orientation = importlib.import_module("ar_wordsearch.recognition.orientation")
    report = importlib.import_module("ar_wordsearch.recognition.word_report")
    reader = recognition.Reader()
    words = report.load_words()
    cases = json.loads((ROOT / "tests/fixtures/t3_annotations.json").read_text(encoding="utf-8"))
    results = [
        evaluate(case, args, t2, reader, orientation.rank_orientations, report.search, words)
        for case in cases
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
