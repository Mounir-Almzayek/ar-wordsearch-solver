"""Evaluate the four quarter-turns of each rectified example using T3 word search."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ar_wordsearch.recognition.orientation import Orientation, rank_orientations
from ar_wordsearch.recognition.reader import Reader

from .word_report import ROOT, load_words, report, search, warp_example


@dataclass
class Region:
    row: int
    col: int
    bounds_g: tuple[int, int, int, int]


def evaluate_grid(reader: Reader, image: np.ndarray, p: int, words: list[str]) -> list[Orientation]:
    """Rank the input raster without access to its applied angle or truth labels."""
    h, w = image.shape[:2]
    cells = [
        Region(y // p, x // p, (x, y, x + p, y + p)) for y in range(0, h, p) for x in range(0, w, p)
    ]

    def count_exact(readings: np.ndarray) -> int:
        return sum(search(readings, word).status == "EXACT" for word in dict.fromkeys(words))

    return rank_orientations(reader, image, cells, count_exact)


def trial(
    reader: Reader,
    case: dict,
    words: list[str],
    image: np.ndarray,
    p: int,
    turn: int,
    details: bool,
) -> list[dict]:
    """Create one rotated input, rank four corrections, then check the selected result."""
    ranked = evaluate_grid(reader, np.rot90(image, turn).copy(), p, words)
    best = ranked[0]
    expected = (-turn) % 4
    decisive = best.word_count > ranked[1].word_count
    title = f"{case['image']} | input {turn * 90} deg CCW"
    print("\n" + "#" * 76 + "\n" + title, flush=True)
    print("Correction    Exact   Uncertain   Missing   Mean confidence")
    rows = []
    for option in sorted(ranked, key=lambda o: o.turns_ccw):
        results = [search(option.readings, word) for word in words]
        groups = {
            status: [r.word for r in results if r.status == status]
            for status in ("EXACT", "UNCERTAIN", "NOT_FOUND")
        }
        chosen = option is best and decisive
        angle = option.turns_ccw * 90
        print(
            f"{angle:>4} deg {option.word_count:>9} {len(groups['UNCERTAIN']):>11} {len(groups['NOT_FOUND']):>9} {option.mean_confidence:>17.4f}   {'<-- WINNER' if chosen else ''}"
        )
        for status, group in groups.items():
            if group:
                print(f"    {status:<10} {' '.join(group)}")
        rows.append(
            dict(
                image=case["image"],
                input_ccw=turn * 90,
                correction_ccw=angle,
                expected_ccw=expected * 90,
                selected=chosen,
                exact=option.word_count,
                uncertain=len(groups["UNCERTAIN"]),
                missing=len(groups["NOT_FOUND"]),
                mean_confidence=round(option.mean_confidence, 6),
                exact_words=" ".join(groups["EXACT"]),
                uncertain_words=" ".join(groups["UNCERTAIN"]),
                missing_words=" ".join(groups["NOT_FOUND"]),
            )
        )
    decision = f"{best.turns_ccw * 90} deg CCW" if decisive else "UNRESOLVED"
    ok = decisive and best.turns_ccw == expected
    print(f"Expected {expected * 90} deg CCW | selected {decision} | {'PASS' if ok else 'FAIL'}")
    if decisive:
        truth = "".join(case["labels"])
        correct = sum(c.char == t for c, t in zip(best.readings.flat, truth))
        print(f"Selected letters vs manual transcription: {correct}/{len(truth)}")
    for option in ranked:
        if details or (decisive and option is best):
            report(option.readings, words, f"{title} | correction {option.turns_ccw * 90} deg")
    return rows


def main() -> None:
    """Print all trials and optionally save one CSV row per correction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all-details", action="store_true", help="Print grids and paths for every candidate"
    )
    parser.add_argument("--csv", type=Path, help="Output file for correction scores")
    args = parser.parse_args()
    cases = json.loads((ROOT / "tests/fixtures/t3_annotations.json").read_text(encoding="utf-8"))
    reader = Reader()
    words = list(dict.fromkeys(load_words()))
    rows = []
    print("All angles counterclockwise. Only distinct EXACT words vote. Ties are unresolved.")
    for case in cases:
        image, p = warp_example(case)
        for turn in range(4):
            rows.extend(trial(reader, case, words, image, p, turn, args.all_details))
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    passed = sum(row["selected"] and row["correction_ccw"] == row["expected_ccw"] for row in rows)
    print(
        f"\nOrientation checks passed: {passed}/{len(cases) * 4} | candidates evaluated: {len(rows)}"
    )


if __name__ == "__main__":
    main()
