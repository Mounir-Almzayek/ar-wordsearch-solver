"""Export body and dot masks plus a color-coded diagnostic for each candidate."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .segmentation import segment

ROOT = Path(__file__).resolve().parents[3] / "assets/templates/arabic"
FAMILIES = ("Amiri", "NotoNaskhArabic", "NotoKufiArabic", "ArefRuqaa")
# Evaluation only. Never passed to the segmentation function.
DOTTED = "بتثجخذزشضظغفقني"


def export(output: Path) -> None:
    """Write lossless masks, BGR diagnostic plots and a presence audit."""
    letters = json.loads((ROOT / "metadata.json").read_text(encoding="utf-8"))["letters"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "audit.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["font", "letter", "code", "dot_groups", "expected_dotted", "presence_check"]
        )
        for family in FAMILIES:
            for name in ("bodies", "dots", "overlay"):
                (output / family / name).mkdir(parents=True, exist_ok=True)
            review = []
            for letter, code in letters.items():
                filename = letter + ".png"
                raw = (ROOT / family / "full" / filename).read_bytes()
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError(f"Unreadable template {family}/{code}")
                parts = segment(image)
                if parts is None:
                    raise ValueError(f"Invalid glyph {family}/{code}")
                ok = bool(parts.groups) == (letter in DOTTED)
                if not ok:
                    review.append(code)
                writer.writerow(
                    [family, letter, code, parts.groups, letter in DOTTED, "OK" if ok else "REVIEW"]
                )
                plot = np.full((*image.shape, 3), 255, np.uint8)
                plot[parts.body > 0] = (179, 94, 16)
                plot[parts.dots > 0] = (17, 97, 237)
                for name, mask in (("bodies", parts.body), ("dots", parts.dots), ("overlay", plot)):
                    (output / family / name / filename).write_bytes(
                        cv2.imencode(".png", mask)[1].tobytes()
                    )
            print(
                f"{family}: {len(letters) - len(review)}/{len(letters)} dot presence matches; review {review}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/arabic"))
    export(parser.parse_args().output)
