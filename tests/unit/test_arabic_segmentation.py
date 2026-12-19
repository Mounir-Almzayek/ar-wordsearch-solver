import cv2
import numpy as np
import pytest

from ar_wordsearch.recognition.arabic.preview import DOTTED, FAMILIES, ROOT
from ar_wordsearch.recognition.arabic.segmentation import segment


@pytest.mark.parametrize("family", FAMILIES)
def test_clean_arabic_masks(family):
    files = list((ROOT / family / "full").glob("*.png"))
    assert len(files) == 28
    for path in files:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 0)
        original = image.copy()
        parts = segment(image)
        assert parts is not None and parts.body.any()
        assert np.array_equal(image, original)
        assert not np.any(parts.body & parts.dots)
        _, ink = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        union = parts.body | parts.dots
        assert not np.any(union & ~ink)
        assert np.count_nonzero(union) >= 0.99 * np.count_nonzero(ink)
        if family == "ArefRuqaa" and path.stem in "شقن":
            # No detached components in these glyphs. Do not invent dot pixels.
            assert not parts.dots.any()
        else:
            assert bool(parts.groups) == (path.stem in DOTTED)
        if path.stem == "ج":
            assert parts.groups == 1
        if path.stem == "ك":
            assert np.array_equal(parts.body, ink)


def test_noise_and_ambiguous_cells():
    image = np.full((64, 64), 255, np.uint8)
    assert segment(image) is None
    image[30:42, 12:52] = 0
    image[10, 8] = 0
    image[15:20, 28:33] = 0
    parts = segment(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    assert parts.groups == 1 and parts.dots[17, 30] and not parts.dots[10, 8]
    image[46:56, 12:52] = 0
    assert segment(image) is None
    with pytest.raises(ValueError):
        segment(image.astype(float))
