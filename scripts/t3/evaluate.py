"""Run python -m scripts.t3.evaluate for a held-out font check."""

from string import ascii_uppercase

import cv2
import numpy as np

from ar_wordsearch.recognition.reader import Reader, Settings


def sample(char: str) -> np.ndarray:
    """Render a fifth, non-template font on a white 64px square."""
    image = np.full((64, 64), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), _ = cv2.getTextSize(char, font, 1.45, 3)
    cv2.putText(image, char, ((64 - width) // 2, (64 + height) // 2), font, 1.45, 0, 3, cv2.LINE_AA)
    return image


def evaluate(
    reader: Reader, samples: list[tuple[str, np.ndarray]]
) -> tuple[np.ndarray, float, float]:
    """Rows are truth A-Z, columns predicted A-Z plus invalid. Include rejects in denominator."""
    if not samples:
        raise ValueError("No samples")
    matrix = np.zeros((26, 27), dtype=int)
    hits = 0
    for char, image in samples:
        reading = reader.read_cell(image)
        col = ascii_uppercase.index(reading.char) if reading.char else 26
        matrix[ascii_uppercase.index(char), col] += 1
        hits += any(c.char == char for c in reading.candidates)
    return matrix, float(matrix.trace() / len(samples)), hits / len(samples)


def run(size: int) -> None:
    samples = [(c, sample(c)) for c in ascii_uppercase]
    if size < 64:
        samples = [
            (c, cv2.GaussianBlur(cv2.resize(im, (size, size)), (3, 3), 0)) for c, im in samples
        ]
    print("Cell size", size)
    for config in (Settings(hole_penalty=0, aspect_penalty=0, stem_penalty=0), Settings()):
        reader = Reader(config=config)
        matrix, accuracy, recall = evaluate(reader, samples)
        print(config, accuracy, recall)
        print(matrix)
        for c, img in samples:
            result = reader.read_cell(img)
            if result.char != c:
                print(c, [(a.char, round(a.score, 3)) for a in result.candidates])


if __name__ == "__main__":
    for size in (64, 20, 16):
        run(size)
