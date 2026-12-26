"""Standalone T3 evaluation. Run python -m scripts.t3.word_report."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.recognition.reader import CellReading, Reader, Settings

ROOT = Path(__file__).resolve().parents[2]
WORDS = ROOT / "data/examples/words.txt"
LOW_CONFIDENCE = 0.30
DIRECTIONS = {
    "E": (0, 1),
    "SE": (1, 1),
    "S": (1, 0),
    "SW": (1, -1),
    "W": (0, -1),
    "NW": (-1, -1),
    "N": (-1, 0),
    "NE": (-1, 1),
}
Point = tuple[int, int]


@dataclass(frozen=True)
class Hit:
    direction: str
    path: tuple[Point, ...]
    substitutions: tuple[int, ...]


@dataclass(frozen=True)
class Result:
    word: str
    status: str
    hits: tuple[Hit, ...]


def load_words(path: Path = WORDS) -> list[str]:
    """Read one uppercase English word per nonempty line."""
    words = [
        line.strip().upper()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not words or any(not w.isascii() or not w.isalpha() for w in words):
        raise ValueError("Expected one English word per line")
    return words


def _scan(grid: np.ndarray, word: str, limit: int, threshold: float) -> tuple[Hit, ...]:
    rows, cols = grid.shape
    hits = []
    for row, col in np.ndindex(grid.shape):
        for direction, (dr, dc) in DIRECTIONS.items():
            n = len(word) - 1
            if not (0 <= row + n * dr < rows and 0 <= col + n * dc < cols):
                continue
            if n == 0 and direction != "E":
                continue
            path = tuple((row + i * dr, col + i * dc) for i in range(len(word)))
            if word == word[::-1] and path > path[::-1]:
                continue
            changes = []
            for i, point in enumerate(path):
                cell: CellReading = grid[point]
                if not cell.valid:
                    break
                if cell.char == word[i]:
                    continue
                if len(changes) >= limit or not cell.confidence < threshold:
                    break
                if not any(c.char == word[i] for c in cell.candidates[1:3]):
                    break
                changes.append(i)
            else:
                hits.append(Hit(direction, path, tuple(changes)))
    return tuple(sorted(hits, key=lambda hit: len(hit.substitutions)))


def search(grid: np.ndarray, word: str, threshold: float = LOW_CONFIDENCE) -> Result:
    """Search all straight paths. Keep alternatives local to a hit, never edit readings."""
    if not word or not 0 <= threshold <= 1:
        raise ValueError("Expected a word and a threshold in [0,1]")
    exact = _scan(grid, word, 0, threshold)
    if exact:
        return Result(word, "EXACT", exact)
    possible = _scan(grid, word, 2, threshold)
    return Result(word, "UNCERTAIN" if possible else "NOT_FOUND", possible)


def _pos(point: Point) -> str:
    return f"({point[0] + 1},{point[1] + 1})"


def report(grid: np.ndarray, words: list[str], title: str) -> list[Result]:
    """Print a one-based report and return structured results for evaluation."""
    rows, cols = grid.shape
    print("\n" + "=" * 76)
    print(f"{title}  |  {rows} x {cols}  |  (row,column) starts at (1,1)")
    print("=" * 76)
    print("    " + "".join(f"{j:3}" for j in range(1, cols + 1)))
    for i, line in enumerate(grid, 1):
        print(f"{i:2} |" + "".join(f"{cell.char or '?':>3}" for cell in line))
    print("\nTargets from data/examples/words.txt")
    print("  ".join(words))
    print(f"\nExact first. Retry with 1-2 changes, confidence < {LOW_CONFIDENCE:.2f}, ranks 2-3.")
    print("E right, W left, N up, S down. Diagonals combine two directions.")
    results = []
    for word in words:
        result = search(grid, word)
        results.append(result)
        print("-" * 76)
        print(f"{word:<12} {result.status:<12}  hits={len(result.hits)}")
        if not result.hits:
            print("  No exact or eligible tolerant path.")
        for hit in result.hits:
            raw = "".join(grid[p].char for p in hit.path)
            print(
                f"  {hit.direction:<2}  {raw} -> {word}    substitutions={len(hit.substitutions)}"
            )
            print("  " + " -> ".join(map(_pos, hit.path)))
            for i in hit.substitutions:
                point = hit.path[i]
                cell = grid[point]
                rank = next(k for k, c in enumerate(cell.candidates, 1) if c.char == word[i])
                print(
                    f"  Letter {i + 1} at {_pos(point)}: {cell.char} -> {word[i]}  rank={rank}  confidence={cell.confidence:.4f}"
                )
                print(
                    "  Candidates: " + "  ".join(f"{c.char} {c.score:.4f}" for c in cell.candidates)
                )
    print("=" * 76)
    print(
        "    ".join(
            f"{status} {sum(r.status == status for r in results)}"
            for status in ("EXACT", "UNCERTAIN", "NOT_FOUND")
        )
    )
    return results


def warp_example(case: dict) -> tuple[np.ndarray, int]:
    """Use only the fixture geometry and original image to read an upright example."""
    path = ROOT / "data/examples" / case["image"]
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    rows, cols = len(case["labels"]), len(case["labels"][0])
    p = 64
    w, h = cols * p, rows * p
    transform = cv2.getPerspectiveTransform(
        np.float32(case["corners"]), np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    )
    grid = cv2.warpPerspective(image, transform, (w, h))
    return grid, p


def read_example(case: dict, reader: Reader) -> np.ndarray:
    """Read the original orientation without applying any correction."""
    grid, p = warp_example(case)
    h, w = grid.shape[:2]
    return np.array(
        [
            [reader.read_cell(grid[y : y + p, x : x + p]) for x in range(0, w, p)]
            for y in range(0, h, p)
        ],
        dtype=object,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare", action="store_true", help="also show original fixed matching on both examples"
    )
    args = parser.parse_args()
    cases = json.loads((ROOT / "tests/fixtures/t3_annotations.json").read_text(encoding="utf-8"))
    modes = [("TWO-STAGE", Reader())]
    if args.compare:
        modes.append(("ORIGINAL FIXED", Reader(config=Settings(max_shift=0))))
    for mode, reader in modes:
        for case in cases:
            report(read_example(case, reader), load_words(), f"{case['image']}  |  {mode}")
