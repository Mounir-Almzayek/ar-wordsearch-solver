"""Compare T1 filters and thresholds, with PSNR enabled only for paired inputs."""

import argparse
import csv
import json
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from ar_wordsearch.metrics.experiments import cell_accuracy, psnr, variants
from ar_wordsearch.video.preprocess import FILTERS, THRESHOLDS, Settings, denoise, ink_mask
from ar_wordsearch.video.source import IMAGE_TYPES, Image

REPEATS = 5


def measure(
    operation: Callable[[Image, Settings], Image], gray: Image, config: Settings
) -> tuple[Image, float]:
    """Warm up, then return last output and median elapsed milliseconds."""
    output = operation(gray, config)
    elapsed = []
    for _ in range(REPEATS):
        start = perf_counter()
        output = operation(gray, config)
        elapsed.append((perf_counter() - start) * 1000)
    return output, median(elapsed)


def benchmark(
    path: Path,
    reference: bool,
    args: argparse.Namespace,
    writer: csv.DictWriter,
    labels: dict[str, dict[str, str]],
) -> None:
    """Evaluate every combination on identical input pixels."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Unreadable input {path}")
    original = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    cases = variants(original, args.seed) if reference else [("snapshot", original)]
    for case, gray in cases:
        for name in FILTERS:
            for size in (3,) if name == "none" else (3, 5):
                config = Settings(noise_filter=name, kernel=size)
                filtered, elapsed = measure(denoise, gray, config)
                score = psnr(original, filtered) if reference else ""
                for threshold in THRESHOLDS:
                    settings = Settings(threshold=threshold, cell_px=args.cell_px)
                    mask, time_ms = measure(ink_mask, filtered, settings)
                    key = f"{path.name}_{case}_{name}{size}_{threshold}"
                    if args.masks and not cv2.imwrite(str(args.output / f"{key}.png"), mask):
                        raise OSError(f"Cannot save {key}")
                    accuracy = ""
                    if key in labels:
                        entry = labels.pop(key)
                        accuracy = cell_accuracy(entry["truth"], entry["predicted"])
                    writer.writerow(
                        dict(
                            id=key,
                            image=path.name,
                            case=case,
                            filter=name,
                            kernel=size if name != "none" else "",
                            threshold=threshold,
                            cell_px=args.cell_px,
                            seed=args.seed if reference else "",
                            filter_ms=elapsed,
                            threshold_ms=time_ms,
                            psnr_db=score,
                            ink_fraction=np.count_nonzero(mask) / mask.size,
                            cell_accuracy=accuracy,
                        )
                    )


def main() -> None:
    """Write measurements and optional mask files for an external T3 evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--reference", type=Path, help="Clean gray or color image for synthetic tests"
    )
    inputs.add_argument("--images", type=Path, help="Directory of real snapshots, no PSNR")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cell-px", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("results/t1/benchmark"))
    parser.add_argument("--masks", action="store_true")
    parser.add_argument(
        "--readings", type=Path, help="JSON of truth and predicted strings by row id"
    )
    args = parser.parse_args()
    try:
        labels = json.loads(args.readings.read_text(encoding="utf-8-sig")) if args.readings else {}
        if not isinstance(labels, dict) or any(
            not isinstance(entry, dict)
            or not isinstance(entry.get("truth"), str)
            or not isinstance(entry.get("predicted"), str)
            for entry in labels.values()
        ):
            parser.error("--readings must map each row id to truth and predicted strings")
        if args.images and args.images.resolve() == args.output.resolve() and args.masks:
            parser.error("Save masks in a separate directory from input images")
        paths = (
            [args.reference]
            if args.reference
            else sorted(
                p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES
            )
        )
        if not paths:
            parser.error("No images found")
        args.output.mkdir(parents=True, exist_ok=True)
        out = args.output / "measurements.csv"
        with out.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames="id image case filter kernel threshold cell_px seed filter_ms threshold_ms psnr_db ink_fraction cell_accuracy".split(),
            )
            writer.writeheader()
            for path in paths:
                benchmark(path, args.reference is not None, args, writer, labels)
        if labels:
            parser.error(f"Unmatched readings: {list(labels)[:3]}")
        print(out)
    except (OSError, KeyError, ValueError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
