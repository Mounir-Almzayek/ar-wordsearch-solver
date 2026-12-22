"""Run T1 exact search on a manually transcribed matrix."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ar_wordsearch.search.solver import load_words, solve


def main() -> None:
    """Read one grid row per line and print JSON results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("--words", type=Path, default=Path("data/words.txt"))
    args = parser.parse_args()
    try:
        rows = args.grid.read_text(encoding="utf-8-sig").splitlines()
        results = solve(
            ["".join(row.split()) for row in rows if row.strip()], load_words(args.words)
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for result in results:
        record = asdict(result)
        for hit, item in zip(result.hits, record["hits"]):
            item["start"] = hit.start
        print(json.dumps(record))


if __name__ == "__main__":
    main()
