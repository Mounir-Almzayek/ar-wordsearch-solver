"""Generate a printable, reproducible Arabic puzzle; never used by runtime recognition."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.alphabet import ARABIC
from ar_wordsearch.search.solver import load_words

from .preview import ROOT


def generate(output: Path) -> None:
    words = load_words(Path("data/words_ar.txt"))
    grid = np.random.default_rng(42).choice(list(ARABIC), size=(8, 8))
    grid[0, :3] = list(words[0][::-1])
    grid[1:4, 4] = list(words[1])
    grid[5, 1:4] = list(words[2])
    cell = 136
    pad = 32
    side = cell * 8 + 2 * pad
    frame = np.full((side, side), 255, np.uint8)
    cv2.rectangle(frame, (pad - 12, pad - 12), (side - pad + 12, side - pad + 12), 0, 7)
    for r, c in np.ndindex(grid.shape):
        raw = cv2.imdecode(
            np.frombuffer(
                (ROOT / "NotoNaskhArabic" / "full" / (grid[r, c] + ".png")).read_bytes(),
                np.uint8,
            ),
            0,
        )
        y, x = pad + r * cell, pad + c * cell
        frame[y : y + cell, x : x + cell] = cv2.resize(
            raw, (cell, cell), interpolation=cv2.INTER_CUBIC
        )
    output.mkdir(parents=True, exist_ok=True)
    (output / "puzzle.png").write_bytes(cv2.imencode(".png", frame)[1].tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/arabic/demo"))
    generate(parser.parse_args().output)
