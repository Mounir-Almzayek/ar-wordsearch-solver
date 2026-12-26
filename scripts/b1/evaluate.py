"""Controlled held-out-font reading and detached-mark visibility audit."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.alphabet import ARABIC, ENGLISH
from ar_wordsearch.recognition.arabic.reader import ArabicReader
from ar_wordsearch.recognition.arabic.segmentation import segment
from ar_wordsearch.recognition.reader import Reader
from scripts.t3.evaluate import sample

from .preview import DOTTED, FAMILIES, ROOT


def evaluate():
    cv2.setNumThreads(1)
    reader = ArabicReader(families=FAMILIES[:-1])
    english = Reader()
    known = ArabicReader()
    rows = []
    for side in (64, 40, 24, 16):
        for blur in (False, True):
            matrix = np.zeros((28, 29), dtype=int)
            en = np.zeros((26, 27), dtype=int)
            visible = total = 0
            for i, char in enumerate(ARABIC):
                raw = cv2.imdecode(
                    np.frombuffer(
                        (ROOT / FAMILIES[-1] / "full" / f"{char}.png").read_bytes(), np.uint8
                    ),
                    0,
                )
                image = cv2.resize(raw, (side, side), interpolation=cv2.INTER_AREA)
                if blur:
                    image = cv2.GaussianBlur(image, (3, 3), 0.7)
                reading = reader.read_cell(image)
                matrix[i, ARABIC.index(reading.char) if reading.char else 28] += 1
                parts = segment(image)
                if char in DOTTED:
                    total += 1
                    visible += bool(parts and parts.groups)
            for i, char in enumerate(ENGLISH):
                image = sample(char)
                image = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
                if blur:
                    image = cv2.GaussianBlur(image, (3, 3), 0.7)
                reading = english.read_cell(image)
                en[i, ENGLISH.index(reading.char) if reading.char else 26] += 1
            rows.append(
                dict(
                    side=side,
                    blur=blur,
                    arabic_correct=int(np.trace(matrix)),
                    english_correct=int(np.trace(en)),
                    detached_marks_visible=visible,
                    dotted_total=total,
                    arabic_matrix=matrix.tolist(),
                    english_matrix=en.tolist(),
                )
            )
    known_rows = []
    for side in (128, 64, 48, 36, 24, 16):
        matrix = np.zeros((28, 29), dtype=int)
        visible = 0
        correct_by_font = {}
        marks_by_font = {}
        for family in FAMILIES:
            correct = marks = 0
            for i, char in enumerate(ARABIC):
                raw = cv2.imdecode(
                    np.frombuffer((ROOT / family / "full" / f"{char}.png").read_bytes(), np.uint8),
                    0,
                )
                image = cv2.resize(raw, (side, side), interpolation=cv2.INTER_AREA)
                reading = known.read_cell(image)
                matrix[i, ARABIC.index(reading.char) if reading.char else 28] += 1
                correct += reading.char == char
                parts = segment(image)
                marks += bool(char in DOTTED and parts and parts.groups)
            correct_by_font[family] = correct
            marks_by_font[family] = marks
            visible += marks
        known_rows.append(
            dict(
                side=side,
                correct=int(np.trace(matrix)),
                total=112,
                visible=visible,
                dotted_total=60,
                correct_by_font=correct_by_font,
                marks_by_font=marks_by_font,
                matrix=matrix.tolist(),
            )
        )
    return dict(
        known_font_resampling=known_rows,
        arabic_truth_order=ARABIC,
        english_truth_order=ENGLISH,
        arabic_held_out_font=FAMILIES[-1],
        english_held_out_font="Hershey Simplex",
        reject_column="last",
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/arabic/heldout.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = evaluate()
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print([{k: v for k, v in row.items() if not k.endswith("matrix")} for row in data["rows"]])
