"""Compare T3 reader latency on manually rectified development grids."""

import json
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import cv2
import numpy as np

from ar_wordsearch.recognition.reader import Reader, Settings

ROOT = Path(__file__).resolve().parents[2]
ROUNDS = 18


@dataclass
class Region:
    row: int
    col: int
    bounds_g: tuple[int, int, int, int]


def benchmark(case: dict, readers: list[Reader]) -> None:
    """Time one full read in one orientation, excluding warp and template loading."""
    path = ROOT / "data/examples" / case["image"]
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    labels = case["labels"]
    rows, cols = len(labels), len(labels[0])
    p = 64
    w, h = cols * p, rows * p
    transform = cv2.getPerspectiveTransform(
        np.float32(case["corners"]), np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    )
    grid = cv2.warpPerspective(image, transform, (w, h))
    cells = [
        Region(i, j, (j * p, i * p, (j + 1) * p, (i + 1) * p))
        for i in range(rows)
        for j in range(cols)
    ]
    print(case["image"], flush=True)
    times = [[] for _ in readers]
    correct = []
    names = ("original", "shift2", "two-stage")
    for name, reader in zip(names, readers):
        for _ in range(2):
            result = reader.read(grid, cells)
        if reader.config.max_shift == 0:
            retries = sum(v.confidence < readers[-1].config.refine_below for v in result.flat)
            print(f"Below threshold including rejects: {retries}/{len(cells)}")
        print(name, "Last cell", result[-1, -1].char, round(result[-1, -1].confidence, 4))
        correct.append(sum(a.char == b for a, b in zip(result.flat, "".join(labels))))
    orders = list(permutations(range(len(readers))))
    for i in range(ROUNDS):
        for index in orders[i % len(orders)]:
            start = perf_counter_ns()
            result = readers[index].read(grid, cells)
            times[index].append((perf_counter_ns() - start) / 1e6)
    for name, values, hits in zip(names, times, correct):
        ms = median(values)
        print(
            f"{name} {hits}/{len(cells)} median={ms:.2f} ms p95={np.percentile(values, 95):.2f} ms reads/s={1000 / ms:.3f}",
            flush=True,
        )
    print(
        f"Two-stage time saved vs full shift: {100 * (1 - median(times[2]) / median(times[1])):.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    cases = json.loads((ROOT / "tests/fixtures/t3_annotations.json").read_text(encoding="utf-8"))
    variants = [
        Reader(config=Settings(max_shift=0)),
        Reader(config=Settings(refine_below=None)),
        Reader(config=Settings(refine_below=0.30)),
    ]
    for case in cases:
        benchmark(case, variants)
